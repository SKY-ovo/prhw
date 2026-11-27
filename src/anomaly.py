"""异常检测：用孤立森林（Isolation Forest）找出"距离—时长—速度"组合异常的骑行。

规则清洗（clean.py）只去掉了物理上不可能的记录。这里再用无监督方法标出统计上罕见的骑行，
例如骑了 2 小时却只到隔壁站（中途长时间停留）、或极短时间内跑了很远（可能是坐标/站点错配）。
这些记录不直接删除，而是打上标记，在实验中做"剔除异常后结论是否改变"的稳健性检验。

运行：python src/anomaly.py
输出：data/processed/anomaly_flags.parquet、outputs/figures/02_anomaly_detection.png、
      outputs/tables/anomaly_summary.csv
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import PROCESSED_DIR, TABLE_DIR, RANDOM_STATE
import viz

CONTAMINATION = 0.01   # 预设约 1% 的记录为异常


def main():
    df = pd.read_parquet(PROCESSED_DIR / "trips_clean.parquet",
                         columns=["ride_id", "dist_km", "duration_s", "speed_kmh", "rideable_type",
                                  "snow_any", "clean_control"])
    X = np.c_[np.log(df["dist_km"]), np.log(df["duration_s"]), np.log1p(df["speed_kmh"]),
              (df["rideable_type"] == "electric_bike").astype(float)]
    rng = np.random.default_rng(RANDOM_STATE)
    fit_idx = rng.choice(len(df), size=min(300_000, len(df)), replace=False)
    iso = IsolationForest(n_estimators=200, contamination=CONTAMINATION,
                          random_state=RANDOM_STATE, n_jobs=-1).fit(X[fit_idx])
    df["iso_score"] = iso.decision_function(X)
    df["iso_anomaly"] = iso.predict(X) == -1
    df[["ride_id", "iso_score", "iso_anomaly"]].to_parquet(PROCESSED_DIR / "anomaly_flags.parquet",
                                                           index=False)

    summ = (df.groupby("iso_anomaly")
            .agg(n=("ride_id", "size"), dist_median_km=("dist_km", "median"),
                 dur_median_min=("duration_s", lambda s: s.median() / 60),
                 speed_median_kmh=("speed_kmh", "median"),
                 share_snow_day=("snow_any", "mean")).round(3))
    # 异常比例在降雪日和非降雪日是否不同（若明显不同，说明异常本身与天气有关，剔除需谨慎）
    rate = df.groupby(np.where(df["snow_any"], "降雪日", np.where(df["clean_control"], "对照日", "其他")))[
        "iso_anomaly"].mean().round(4)
    summ.to_csv(TABLE_DIR / "anomaly_summary.csv")
    print(summ.to_string()); print("异常比例：", rate.to_dict())

    viz.setup()
    import matplotlib.pyplot as plt
    s = df.sample(150_000, random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    n = s[~s["iso_anomaly"]]; a = s[s["iso_anomaly"]]
    ax.scatter(n["duration_s"] / 60, n["dist_km"], s=2, color=viz.NEUTRAL, alpha=0.15,
               linewidths=0, label="正常", rasterized=True)
    ax.scatter(a["duration_s"] / 60, a["dist_km"], s=5, color=viz.CAT[7], alpha=0.7,
               linewidths=0, label=f"孤立森林判定异常（约 {CONTAMINATION:.0%}）", rasterized=True)
    ax.set_xscale("log"); ax.set_yscale("log")
    viz.plain_log_ticks(ax, "x", (1, 2, 5, 10, 20, 50, 100, 180))
    viz.plain_log_ticks(ax, "y", (0.1, 0.2, 0.5, 1, 2, 5, 10, 20))
    ax.set_xlabel("骑行时长（分钟，对数轴）"); ax.set_ylabel("起终点直线距离（km，对数轴）")
    ax.set_title("异常检测：距离与时长组合罕见的骑行")
    ax.legend(loc="upper left", markerscale=4)
    viz.save(fig, "02_anomaly_detection")


if __name__ == "__main__":
    main()
