"""聚类：把起点站按地理位置聚成"起点邻域"，作为实验中控制起点的分层变量。

单个站点在降雪日的骑行量往往很少（很多站一天只有几单），直接按站分层会使大量分层格子
只有一侧有数据。把相邻站点聚成邻域，可以在"同一起点附近"的前提下保留足够样本。
回归分析中仍用站点固定效应做最细粒度的控制，两者互为补充。

运行：python src/cluster.py
输出：data/processed/station_neighborhoods.csv、outputs/figures/03_station_clusters.png、
      outputs/tables/cluster_k_selection.csv
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from config import PROCESSED_DIR, TABLE_DIR, N_NEIGHBORHOODS, RANDOM_STATE
import viz


def to_xy_km(lat, lng, lat0=41.88):
    """经纬度近似投影为平面 km 坐标，使 KMeans 的欧氏距离有实际意义。"""
    return np.c_[(lng + 87.63) * 111.32 * np.cos(np.radians(lat0)), (lat - lat0) * 110.57]


def main():
    trips = pd.read_parquet(PROCESSED_DIR / "trips_clean.parquet",
                            columns=["start_station_name", "s_lat", "s_lng"])
    st = (trips.groupby("start_station_name")
          .agg(lat=("s_lat", "first"), lng=("s_lng", "first"), n_trips=("s_lat", "size"))
          .reset_index())
    X = to_xy_km(st["lat"].values, st["lng"].values)
    w = st["n_trips"].values

    # 选 k：看惯性（肘部）和轮廓系数；同时要求每个邻域的平均半径不要太大（"附近"的含义）
    rows = []
    for k in [20, 30, 40, 50, 60, 80, 100, 120]:
        km = KMeans(k, n_init=5, random_state=RANDOM_STATE).fit(X, sample_weight=w)
        d = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_, random_state=RANDOM_STATE),
                     "median_dist_to_center_km": np.median(d),
                     "p90_dist_to_center_km": np.quantile(d, 0.9)})
    ksel = pd.DataFrame(rows)
    ksel.to_csv(TABLE_DIR / "cluster_k_selection.csv", index=False)
    print(ksel.round(3).to_string(index=False))

    km = KMeans(N_NEIGHBORHOODS, n_init=10, random_state=RANDOM_STATE).fit(X, sample_weight=w)
    st["neighborhood"] = km.labels_
    st["dist_to_center_km"] = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    st.to_csv(PROCESSED_DIR / "station_neighborhoods.csv", index=False)

    viz.setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    cmap = plt.get_cmap("tab20")
    ax.scatter(st["lng"], st["lat"], c=[cmap(i % 20) for i in st["neighborhood"]],
               s=np.clip(np.sqrt(st["n_trips"]) / 3, 2, 40), linewidths=0, alpha=0.85)
    ax.set_title(f"起点站聚成 {N_NEIGHBORHOODS} 个邻域（KMeans，按骑行量加权）")
    ax.set_xlabel("经度"); ax.set_ylabel("纬度"); ax.set_aspect(1 / np.cos(np.radians(41.88)))
    ax.grid(False)
    ax2 = axes[1]
    ax2.plot(ksel["k"], ksel["median_dist_to_center_km"], marker="o", color=viz.SNOW,
             label="站点到邻域中心距离（中位数）")
    ax2.plot(ksel["k"], ksel["p90_dist_to_center_km"], marker="o", color=viz.NOSNOW,
             label="站点到邻域中心距离（90 分位）")
    ax2.axvline(N_NEIGHBORHOODS, color=viz.NEUTRAL, lw=1, ls="--")
    ax2.set_xlabel("邻域个数 k"); ax2.set_ylabel("km"); ax2.set_title("k 的选择：邻域有多\"近\"")
    ax2.legend(loc="upper right")
    viz.save(fig, "03_station_clusters")
    print(st.groupby("neighborhood").size().describe().round(1))


if __name__ == "__main__":
    main()
