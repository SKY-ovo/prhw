"""探索性分析：统计描述、可视化、相关性分析。

运行：python src/eda.py
输出：outputs/figures/01_*.png、04_*.png、05_*.png、06_*.png；outputs/tables/daily_summary.csv 等
"""
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, TABLE_DIR
import viz
import matplotlib.pyplot as plt


def group_label(df):
    return np.where(df["snow_any"], "降雪日", np.where(df["clean_control"], "对照日（无雪无积雪）", "其他（仅有积雪等）"))


def daily_summary(df):
    d = (df.groupby("date")
         .agg(n_rides=("ride_id", "size"), dist_median=("dist_km", "median"),
              dist_mean=("dist_km", "mean"), share_near_1km=("near_1km", "mean"),
              share_member=("member_casual", lambda s: (s == "member").mean()),
              share_ebike=("rideable_type", lambda s: (s == "electric_bike").mean()),
              weekend=("weekend", "first"), holiday=("holiday", "first"), winter=("winter", "first"),
              SNOW=("SNOW", "first"), SNWD=("SNWD", "first"), PRCP=("PRCP", "first"),
              TAVG=("TAVG", "first"), AWND=("AWND", "first"),
              snow_any=("snow_any", "first"), clean_control=("clean_control", "first"))
         .reset_index())
    d["group"] = group_label(d)
    return d


def fig_daily_rides(d):
    winters = sorted(d["winter"].unique())
    fig, axes = plt.subplots(len(winters), 1, figsize=(11, 2.6 * len(winters)), sharey=True)
    for ax, wi in zip(axes, winters):
        x = d[d["winter"] == wi].sort_values("date")
        dates = pd.to_datetime(x["date"])
        ax.plot(dates, x["n_rides"], color=viz.NEUTRAL, lw=1.2)
        s = x["snow_any"]
        ax.scatter(dates[s], x.loc[s, "n_rides"], s=np.clip(x.loc[s, "SNOW"], 10, 120),
                   color=viz.SNOW, zorder=3, edgecolor="white", linewidth=1, label="降雪日（点越大雪越大）")
        ax.set_title(f"{wi} 冬季", fontsize=11)
        ax.set_ylabel("当日骑行数")
    axes[0].legend(loc="upper right")
    fig.suptitle("每日骑行量：降雪日普遍是低谷", x=0.06, ha="left", fontweight="bold", fontsize=14)
    fig.tight_layout()
    viz.save(fig, "01_daily_rides_snow")


def fig_raw_distance(df):
    g = group_label(df)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    bins = np.logspace(np.log10(0.1), np.log10(20), 36)
    for lab, col in [("对照日（无雪无积雪）", viz.NOSNOW), ("降雪日", viz.SNOW)]:
        x = df.loc[g == lab, "dist_km"]
        axes[0].hist(x, bins=bins, density=True, histtype="step", lw=2, color=col,
                     label=f"{lab[:3]}：中位数 {x.median():.2f} km")
        xs = np.sort(x.values); axes[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=col, label=lab)
    axes[0].set_xscale("log"); axes[0].set_xlabel("起终点直线距离（km，对数轴）"); axes[0].set_ylabel("密度")
    axes[0].set_title("未控制任何因素时的距离分布"); axes[0].legend(loc="upper right", fontsize=9)
    axes[1].set_xscale("log"); axes[1].set_xlabel("起终点直线距离（km，对数轴）"); axes[1].set_ylabel("累计比例")
    viz.plain_log_ticks(axes[0]); viz.plain_log_ticks(axes[1])
    axes[1].set_title("累计分布：降雪日曲线整体偏左（更近）"); axes[1].legend(loc="upper left")
    viz.save(fig, "04_distance_distribution_raw")


def fig_correlation(d):
    cols = {"n_rides": "骑行量", "dist_median": "距离中位数", "share_near_1km": "1km内还车比例",
            "share_member": "会员占比", "share_ebike": "电动车占比", "TAVG": "平均气温",
            "SNOW": "降雪量", "SNWD": "积雪深度", "PRCP": "降水量", "AWND": "风速"}
    c = d[list(cols)].rename(columns=cols).corr(method="spearman")
    c.round(3).to_csv(TABLE_DIR / "daily_spearman_corr.csv")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=45, ha="right"); ax.set_yticks(range(len(c)), c.index)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(c.iloc[i, j]) > 0.6 else viz.TEXT)
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman 相关系数")
    ax.set_title("日度相关性：距离与天气、用户构成都相关（需控制混杂）")
    viz.save(fig, "05_daily_correlation")
    return c


def composition(df):
    g = group_label(df)
    t = (df.assign(group=g).groupby("group")
         .agg(骑行数=("ride_id", "size"), 天数=("date", "nunique"),
              距离中位数_km=("dist_km", "median"), 距离均值_km=("dist_km", "mean"),
              一公里内还车比例=("near_1km", "mean"),
              会员占比=("member_casual", lambda s: (s == "member").mean()),
              电动车占比=("rideable_type", lambda s: (s == "electric_bike").mean()),
              周末占比=("weekend", "mean"), 早晚高峰占比=("hour_bin", lambda s: s.isin(["早高峰6-10", "晚高峰15-19"]).mean()),
              平均气温=("TAVG", "mean")).round(3))
    t.to_csv(TABLE_DIR / "group_composition.csv")
    print(t.T.to_string())

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    groups = ["对照日（无雪无积雪）", "降雪日"]; colors = [viz.NOSNOW, viz.SNOW]
    for ax, (col, lab) in zip(axes, [("会员占比", "会员占比"), ("电动车占比", "电动车占比"), ("早晚高峰占比", "早晚高峰占比")]):
        vals = [t.loc[gp, col] for gp in groups]
        bars = ax.bar(["对照日", "降雪日"], vals, color=colors, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center", color=viz.TEXT)
        ax.set_ylim(0, 1); ax.set_title(lab, fontsize=12); ax.grid(axis="x", visible=False)
    fig.suptitle("降雪日的骑行人群不一样：会员更多、通勤时段更多，这些都会影响距离", x=0.02, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    viz.save(fig, "06_group_composition")
    return t


def main():
    viz.setup()
    df = pd.read_parquet(PROCESSED_DIR / "trips_clean.parquet")
    d = daily_summary(df)
    d.to_csv(TABLE_DIR / "daily_summary.csv", index=False)
    fig_daily_rides(d)
    fig_raw_distance(df)
    c = fig_correlation(d)
    print(c.round(2).to_string())
    composition(df)
    print(d.groupby("group").agg(days=("date", "size"), rides_per_day=("n_rides", "mean"),
                                 dist_median=("dist_median", "mean")).round(2))


if __name__ == "__main__":
    main()
