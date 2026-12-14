#!/usr/bin/env python3
"""Split EVOBC OBC by character class and generate paired inpainting data."""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps


SPLITS = ("train", "val", "test")
LEVELS = (("small", 10, 15, 20), ("medium", 25, 30, 35), ("large", 40, 45, 50))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Sample:
    source: Path
    character: str
    split: str
    clean: Path
    threshold: int
    mask_status: str = "not_selected"
    variants: dict = field(default_factory=dict)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="OBC folder with numeric class directories")
    parser.add_argument("--output", required=True, type=Path, help="New output directory outside --source")
    parser.add_argument("--ratios", nargs=3, type=float, default=(0.8, 0.1, 0.1),
                        metavar=("TRAIN", "VAL", "TEST"), help="Split ratios or weights (default: 80 10 10)")
    parser.add_argument("--mask-fraction", type=float, default=0.3,
                        help="Fraction of clean images to mask in each split (default: 0.3)")
    parser.add_argument("--size", type=int, default=256, help="Square PNG size (default: 256)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--polarity", choices=("auto", "dark-on-light", "light-on-dark"),
                        default="auto", help="Expected input foreground/background polarity")
    parser.add_argument("--keep-grayscale", action="store_true",
                        help="Save grayscale glyphs instead of the default binarized glyphs")
    parser.add_argument("--mask-attempts", type=int, default=24, help="Candidate masks per glyph (default: 24)")
    args = parser.parse_args()

    if any(not math.isfinite(r) or r <= 0 for r in args.ratios):
        parser.error("--ratios must contain three positive, finite numbers")
    max_ratio = max(args.ratios)
    weights = [r / max_ratio for r in args.ratios]
    args.ratios = [r / sum(weights) for r in weights]
    if not 0 <= args.mask_fraction <= 1:
        parser.error("--mask-fraction must be in [0, 1]")
    if args.size < 16 or args.mask_attempts < 1:
        parser.error("--size must be at least 16 and --mask-attempts at least 1")
    args.source = args.source.resolve()
    args.output = args.output.resolve()
    if not args.source.is_dir():
        parser.error(f"Source directory does not exist: {args.source}")
    if args.source == args.output or args.source in args.output.parents:
        parser.error("--output must be outside --source")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    return parser, args


def split_counts(size, ratios, rng):
    """Round class quotas, with one image per split whenever possible."""
    if size < 3:
        counts = [int(size > 0), 0, 0]
        if size == 2:
            # Keep one training image. Balance ties across classes via the seed.
            other = max((1, 2), key=lambda i: (ratios[i], rng.random()))
            counts[other] = 1
        return counts

    ideal = [ratio * size for ratio in ratios]
    counts = [math.floor(quota) for quota in ideal]
    order = sorted(range(3), key=lambda i: ideal[i] - counts[i], reverse=True)
    for index in order[:size - sum(counts)]:
        counts[index] += 1
    for index in range(3):
        if counts[index] == 0:
            donor = max((i for i in range(3) if counts[i] > 1),
                        key=lambda i: counts[i] - ideal[i])
            counts[donor] -= 1
            counts[index] = 1
    return counts


def otsu_threshold(gray):
    counts = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    weights = counts.cumsum()[:-1]
    totals = np.cumsum(counts * np.arange(256))
    denominator = weights * (gray.size - weights)
    valid = denominator > 0
    if not valid.any():
        return int(gray[0, 0])
    score = np.full(255, -1.0)
    difference = totals[-1] * weights / gray.size - totals[:-1]
    score[valid] = difference[valid] ** 2 / denominator[valid]
    return int(score.argmax())


def normalize_glyph(path, size, polarity, keep_grayscale):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(background, rgba)
        gray_image = image.convert("L")

    padding = max(1, round(size * 0.04))
    inner_size = size - 2 * padding
    scale = inner_size / max(gray_image.size)
    dimensions = tuple(max(1, round(length * scale)) for length in gray_image.size)
    gray = np.asarray(gray_image.resize(dimensions, Image.Resampling.LANCZOS))
    canvas = np.full((size, size), 255, dtype=np.uint8)
    if gray.min() == gray.max():
        return canvas, 127
    threshold = otsu_threshold(gray)
    dark = gray <= threshold
    if polarity == "auto":
        border = np.concatenate((dark[0], dark[-1], dark[:, 0], dark[:, -1]))
        dark_count = np.count_nonzero(border)
        dark_background = dark_count > border.size / 2
        if dark_count * 2 == border.size:
            dark_background = np.count_nonzero(dark) > dark.size / 2
    else:
        dark_background = polarity == "light-on-dark"

    if dark_background:
        gray = 255 - gray
        threshold = 254 - threshold
    if not keep_grayscale:
        gray = np.where(gray <= threshold, 0, 255).astype(np.uint8)
        threshold = 127

    height, width = gray.shape
    top, left = (size - height) // 2, (size - width) // 2
    canvas[top:top + height, left:left + width] = gray
    return canvas, threshold


def mask_triplet(foreground, grid, rng, attempts):
    """Grow one irregular region per glyph to meet all three pixel quotas."""
    ys, xs = np.where(foreground)
    total = len(xs)
    if total < 5:
        return None
    y, x = grid
    for _ in range(attempts):
        index = rng.randrange(total)
        dx, dy = x - xs[index], y - ys[index]
        angle = rng.uniform(0, math.tau)
        major = dx * math.cos(angle) + dy * math.sin(angle)
        minor = (-dx * math.sin(angle) + dy * math.cos(angle)) * rng.uniform(1.1, 1.6)
        azimuth = np.arctan2(minor, major)
        phase = rng.uniform(0, math.tau)
        radius = np.hypot(major, minor) / (1 + 0.16 * np.sin(3 * azimuth + phase)
                                          + 0.07 * np.cos(5 * azimuth - phase))
        # Ties in the distance map can cause jumps in the foreground counts.
        distances, frequencies = np.unique(radius[foreground], return_counts=True)
        removed = frequencies.cumsum()
        masks = {}
        for name, lower, target, upper in LEVELS:
            eligible = np.flatnonzero((removed * 100 >= lower * total)
                                      & (removed * 100 <= upper * total))
            for candidate in sorted(eligible, key=lambda i: abs(100 * removed[i] - target * total)):
                mask = radius <= distances[candidate]
                if np.count_nonzero(mask) > removed[candidate]:
                    masks[name] = (mask, int(removed[candidate]), total)
                    break
        if len(masks) == len(LEVELS):
            return masks
    return None


def save_png(array, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(destination, compress_level=3)


def prepare_clean(args, stage, class_dirs, rng):
    samples = []
    errors = []
    counts_by_class = {}
    pending = stage / "pending"
    pending.mkdir()
    for number, class_dir in enumerate(class_dirs, start=1):
        files = sorted(path for path in class_dir.rglob("*")
                       if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                       and not any(part.startswith(".") for part in path.relative_to(class_dir).parts))
        clean = []
        for index, path in enumerate(files, start=1):
            try:
                gray, threshold = normalize_glyph(path, args.size, args.polarity, args.keep_grayscale)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                errors.append(f"{path.relative_to(args.source)}: {exc}")
                continue
            temporary = pending / f"{index:06d}.png"
            save_png(gray, temporary)
            clean.append((path.relative_to(args.source), temporary, threshold))

        rng.shuffle(clean)
        counts = split_counts(len(clean), args.ratios, rng)
        counts_by_class[class_dir.name] = dict(zip(SPLITS, counts))
        offset = 0
        for split, count in zip(SPLITS, counts):
            for source, temporary, threshold in clean[offset:offset + count]:
                output = Path(split) / "clean" / class_dir.name / temporary.name
                (stage / output).parent.mkdir(parents=True, exist_ok=True)
                temporary.rename(stage / output)
                samples.append(Sample(source, class_dir.name, split, output, threshold))
            offset += count
        if number % 100 == 0 or number == len(class_dirs):
            print(f"Clean split: {number}/{len(class_dirs)} classes, {len(samples)} images", flush=True)
    pending.rmdir()
    return samples, counts_by_class, errors


def prepare_masks(args, stage, samples, rng):
    groups = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        groups[sample.split][sample.character].append(sample)
    grid = np.indices((args.size, args.size), dtype=np.float64)
    requested = {}
    made = Counter()
    for split in SPLITS:
        batches = groups[split]
        target = math.floor(sum(map(len, batches.values())) * args.mask_fraction + 0.5)
        requested[split] = target
        ideals = {key: len(batch) * args.mask_fraction for key, batch in batches.items()}
        quotas = {key: math.floor(ideal) for key, ideal in ideals.items()}
        order = sorted(batches, key=lambda key: (ideals[key] - quotas[key], rng.random()), reverse=True)
        for key in order[:target - sum(quotas.values())]:
            quotas[key] += 1

        print(f"Masks: {split}, target {target} glyphs", flush=True)
        for key, batch in batches.items():
            rng.shuffle(batch)
            completed = 0
            for sample in batch:
                if completed >= quotas[key]:
                    break
                with Image.open(stage / sample.clean) as image:
                    clean = np.array(image)
                triplet = mask_triplet(clean <= sample.threshold, grid, rng, args.mask_attempts)
                if triplet is None:
                    sample.mask_status = "no_valid_triplet"
                    continue
                for level, (mask, removed, total) in triplet.items():
                    folder = Path(split) / level
                    suffix = Path(sample.character) / sample.clean.name
                    damaged = folder / "damaged" / suffix
                    mask_file = folder / "mask" / suffix
                    save_png(np.where(mask, 255, clean).astype(np.uint8), stage / damaged)
                    save_png(mask.astype(np.uint8) * 255, stage / mask_file)
                    sample.variants[level] = {
                        "damaged": damaged.as_posix(), "mask": mask_file.as_posix(),
                        "removed_stroke_pixels": removed, "total_stroke_pixels": total,
                        "stroke_loss_fraction": removed / total,
                        "mask_area_fraction": np.count_nonzero(mask) / mask.size,
                    }
                sample.mask_status = "masked"
                completed += 1
                made[split] += 1
                if made[split] % 500 == 0:
                    print(f"Masks: {split}, {made[split]}/{target} triplets", flush=True)
        print(f"Masks: {split}, saved {made[split]}/{target} triplets", flush=True)
    return requested, made


def write_reports(args, stage, samples, counts_by_class, errors, requested, made):
    split_counts_all = Counter(sample.split for sample in samples)
    failed = Counter(s.split for s in samples if s.mask_status == "no_valid_triplet")
    masked_by_class = Counter((s.character, s.split) for s in samples if s.variants)
    with (stage / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for sample in sorted(samples, key=lambda item: item.source.as_posix()):
            record = {"source": sample.source.as_posix(), "character": sample.character,
                      "split": sample.split, "clean": sample.clean.as_posix(),
                      "foreground_threshold": sample.threshold, "mask_status": sample.mask_status,
                      "variants": sample.variants}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    lines = [f"source: {args.source}", f"seed: {args.seed}", f"ratios: {args.ratios}",
             f"size: {args.size}", f"polarity: {args.polarity}",
             f"binarized: {not args.keep_grayscale}", f"mask_fraction: {args.mask_fraction}",
             f"mask_attempts: {args.mask_attempts}", f"unreadable_images: {len(errors)}", "",
             "split\tclean\trequested_masked_glyphs\tactual_masked_glyphs\tfailed_mask_candidates"]
    lines += [f"{s}\t{split_counts_all[s]}\t{requested[s]}\t{made[s]}\t{failed[s]}" for s in SPLITS]
    lines += ["", "character\ttrain\tval\ttest\tmasked_train\tmasked_val\tmasked_test"]
    for character, counts in counts_by_class.items():
        row = [character] + [str(counts[s]) for s in SPLITS] + [str(masked_by_class[character, s]) for s in SPLITS]
        lines.append("\t".join(row))
    if errors:
        lines += ["", "Unreadable source images", *errors]
    (stage / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser, args = parse_args()
    class_dirs = sorted(path for path in args.source.iterdir() if path.is_dir() and path.name.isdecimal())
    if not class_dirs:
        parser.error(f"No numeric class directories found under {args.source}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.output.name}-", dir=args.output.parent) as working:
        stage = Path(working) / "dataset"
        stage.mkdir()
        for split in SPLITS:
            (stage / split / "clean").mkdir(parents=True)
            for name, *_ in LEVELS:
                for kind in ("damaged", "mask"):
                    (stage / split / name / kind).mkdir(parents=True)
        samples, counts_by_class, errors = prepare_clean(args, stage, class_dirs, random.Random(args.seed))
        if not samples:
            example = f" First error: {errors[0]}" if errors else ""
            parser.error(f"No readable images found under {args.source}.{example}")
        requested, made = prepare_masks(args, stage, samples, random.Random(args.seed + 1))
        write_reports(args, stage, samples, counts_by_class, errors, requested, made)
        if args.output.exists():
            parser.error(f"Output directory already exists: {args.output}")
        stage.rename(args.output)

    if errors or any(made[split] < requested[split] for split in SPLITS):
        print("Some images or masks could not be prepared. See summary.txt for counts.", flush=True)
    print(f"Saved dataset: {args.output}", flush=True)


if __name__ == "__main__":
    main()
