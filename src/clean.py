"""数据清洗：读取冬季骑行记录，逐步剔除异常记录，计算起终点距离，接上天气。

运行：python src/clean.py
输出：data/processed/trips_clean.parquet（清洗后的骑行）
      outputs/tables/cleaning_funnel.csv（每一步剔除了多少条）
      outputs/tables/stations.csv（站点标准坐标）
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from config import (DRIVE_DIR, PROCESSED_DIR, TABLE_DIR, WINTER_MONTHS, MIN_DURATION_S,
                    MAX_DURATION_S, LAT_RANGE, LNG_RANGE, NON_PUBLIC_STATION_KEYWORDS,
                    MAX_SPEED_KMH, HOUR_BINS, HOUR_LABELS)
from weather import load_weather

USECOLS = ["ride_id", "rideable_type", "started_at", "ended_at", "start_station_name",
           "end_station_name", "start_lat", "start_lng", "end_lat", "end_lng", "member_casual"]


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def load_raw() -> pd.DataFrame:
    frames = []
    for ym in WINTER_MONTHS:
        f = DRIVE_DIR / f"{ym}-divvy-tripdata.csv"
        frames.append(pd.read_csv(f, usecols=USECOLS))
    df = pd.concat(frames, ignore_index=True)
    df["started_at"] = pd.to_datetime(df["started_at"], format="mixed")
    df["ended_at"] = pd.to_datetime(df["ended_at"], format="mixed")
    return df


def station_coords(df: pd.DataFrame) -> pd.DataFrame:
    """站点标准坐标。

    同一站点在不同年份会换 station_id，但站名稳定，所以用站名做主键。
    经典车必须在桩上借还，坐标就是站点坐标；电动车坐标有 GPS 漂移。
    因此优先取经典车记录坐标的中位数，没有经典车记录的站点再用全部记录的中位数。
    """
    s = pd.concat([
        df[["start_station_name", "start_lat", "start_lng", "rideable_type"]]
        .set_axis(["name", "lat", "lng", "type"], axis=1),
        df[["end_station_name", "end_lat", "end_lng", "rideable_type"]]
        .set_axis(["name", "lat", "lng", "type"], axis=1),
    ]).dropna()
    classic = s[s["type"] == "classic_bike"].groupby("name")[["lat", "lng"]].median()
    allrec = s.groupby("name")[["lat", "lng"]].median()
    n = s.groupby("name").size().rename("n_records")
    coords = classic.combine_first(allrec).join(n)
    coords["coord_source"] = np.where(coords.index.isin(classic.index), "classic", "all")
    return coords


def clean(df: pd.DataFrame):
    funnel = [("原始记录（11–3 月）", len(df))]

    def step(mask, label):
        nonlocal df
        df = df[mask].copy()
        funnel.append((label, len(df)))

    # 月度文件按还车时间归档，会混入少量前一个月（如 10 月 31 日）开始的骑行，这些日子不在研究窗口内
    step(df["started_at"].dt.month.isin([11, 12, 1, 2, 3]), "剔除开始时间不在 11–3 月的记录")
    df["duration_s"] = (df["ended_at"] - df["started_at"]).dt.total_seconds()
    step(df["duration_s"] >= MIN_DURATION_S, f"剔除时长 <{MIN_DURATION_S}s（含负时长）")
    step(df["duration_s"] <= MAX_DURATION_S, f"剔除时长 >{MAX_DURATION_S // 3600}h")
    step(df[["end_lat", "end_lng"]].notna().all(axis=1), "剔除终点坐标缺失")
    in_box = (df["start_lat"].between(*LAT_RANGE) & df["end_lat"].between(*LAT_RANGE)
              & df["start_lng"].between(*LNG_RANGE) & df["end_lng"].between(*LNG_RANGE))
    step(in_box, "剔除坐标超出芝加哥范围")
    step(df["start_station_name"].notna() & df["end_station_name"].notna(),
         "剔除起点或终点无站点（无桩停放的电动车）")
    pat = "|".join(NON_PUBLIC_STATION_KEYWORDS)
    nonpublic = (df["start_station_name"].str.lower().str.contains(pat)
                 | df["end_station_name"].str.lower().str.contains(pat))
    step(~nonpublic, "剔除仓库/维修/测试站点")

    coords = station_coords(df)
    df = df.join(coords[["lat", "lng"]].add_prefix("s_"), on="start_station_name")
    df = df.join(coords[["lat", "lng"]].add_prefix("e_"), on="end_station_name")
    df["dist_km"] = haversine_km(df["s_lat"], df["s_lng"], df["e_lat"], df["e_lng"])

    # 同站借还（环形骑行）单独记录后剔除：距离为 0，出行目的（休闲兜风）与"去哪个站还车"不是一回事
    # 另有少数"不同站名、同一位置"的情况（如 Streeter Dr/Grand Ave 与 Streeter Dr & Grand Ave），
    # 起终点相距不到 100 m，按同站借还处理
    df["round_trip"] = (df["start_station_name"] == df["end_station_name"]) | (df["dist_km"] < 0.1)
    step(~df["round_trip"], "剔除同站借还（含相距 <100 m 的同址站点）")

    # 速度异常（规则型异常检测）：超过车型的物理上限，多为记录错误
    df["speed_kmh"] = df["dist_km"] / (df["duration_s"] / 3600)
    cap = df["rideable_type"].map(MAX_SPEED_KMH).fillna(45.0)
    step(df["speed_kmh"] <= cap, "剔除速度超过物理上限")
    return df, coords, pd.DataFrame(funnel, columns=["步骤", "剩余记录数"])


def add_features(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    df["date"] = df["started_at"].dt.date
    df["hour"] = df["started_at"].dt.hour
    df["hour_bin"] = pd.cut(df["hour"], HOUR_BINS, right=False, labels=HOUR_LABELS).astype(str)
    df["dow"] = df["started_at"].dt.dayofweek
    df["weekend"] = df["dow"] >= 5
    df["ym"] = df["started_at"].dt.strftime("%Y-%m")
    m, y = df["started_at"].dt.month, df["started_at"].dt.year
    df["winter"] = np.where(m >= 11, y.astype(str) + "-" + (y + 1).astype(str).str[-2:],
                            (y - 1).astype(str) + "-" + y.astype(str).str[-2:])
    hol = USFederalHolidayCalendar().holidays("2024-01-01", "2025-12-31")
    d = pd.to_datetime(df["date"])
    df["holiday"] = d.isin(hol) | ((d.dt.month == 12) & (d.dt.day >= 24)) | ((d.dt.month == 1) & (d.dt.day == 1))
    df = df.merge(weather, on="date", how="left")
    df["log_dist"] = np.log(df["dist_km"])
    df["near_1km"] = df["dist_km"] < 1.0
    return df


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    n_raw = len(raw)
    # 记录同站借还比例（剔除前），后面用作补充指标
    df, coords, funnel = clean(raw)
    df = add_features(df, load_weather())
    funnel["剔除数"] = (-funnel["剩余记录数"].diff()).fillna(0).astype(int)
    funnel["剩余占比"] = (funnel["剩余记录数"] / n_raw).round(4)
    funnel.to_csv(TABLE_DIR / "cleaning_funnel.csv", index=False)
    coords.to_csv(TABLE_DIR / "stations.csv")
    cols = ["ride_id", "rideable_type", "member_casual", "started_at", "start_station_name",
            "end_station_name", "s_lat", "s_lng", "e_lat", "e_lng", "duration_s", "dist_km",
            "log_dist", "near_1km", "speed_kmh", "date", "hour", "hour_bin", "dow", "weekend",
            "ym", "winter", "holiday", "SNOW", "SNWD", "PRCP", "TMAX", "TMIN", "TAVG", "AWND",
            "snow_trace", "snow_any", "snow_10mm", "snow_25mm", "snow_cover", "snow_next_day",
            "clean_control", "rain_day", "temp_bin", "snow_amount_bin"]
    df[cols].to_parquet(PROCESSED_DIR / "trips_clean.parquet", index=False)
    print(funnel.to_string(index=False))
    print(f"站点数：{len(coords)}；清洗后骑行：{len(df):,}")


if __name__ == "__main__":
    main()
