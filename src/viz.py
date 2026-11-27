"""统一的绘图样式：中文字体、配色、细线条、弱化网格。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体：按顺序找第一个系统里有的（macOS / Windows / Linux）
_CANDIDATES = ["PingFang SC", "Heiti SC", "Songti SC", "Arial Unicode MS", "Microsoft YaHei",
               "SimHei", "WenQuanYi Zen Hei", "Noto Sans CJK SC", "Source Han Sans SC"]
_available = {f.name for f in font_manager.fontManager.ttflist}
_font = next((f for f in _CANDIDATES if f in _available), None)

SNOW = "#257de0"      # 降雪日：蓝
NOSNOW = "#f47230"    # 非降雪日：橙
NEUTRAL = "#8a8a8a"
TEXT = "#191919"
TEXT2 = "#666666"
SEQ = "Blues"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def setup():
    rc = {
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlesize": 13,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "lines.linewidth": 2,
        "legend.frameon": False, "axes.unicode_minus": False, "mathtext.fontset": "dejavusans",
    }
    if _font:
        rc["font.sans-serif"] = [_font, "DejaVu Sans"]
        rc["font.family"] = "sans-serif"
    plt.rcParams.update(rc)


def save(fig, name):
    from config import FIG_DIR
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)


def plain_log_ticks(ax, axis="x", ticks=(0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)):
    """对数轴用普通数字刻度（避免 10^-1 这类上标在中文字体下缺字形）。"""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
