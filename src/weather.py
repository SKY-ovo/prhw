"""读取 NOAA GHCN-Daily 天气数据，并构造各种降雪日定义。"""
import numpy as np
import pandas as pd

from config import WEATHER_DIR, TEMP_BINS


def load_weather() -> pd.DataFrame:
    files = sorted(WEATHER_DIR.glob("*.csv"))
    w = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    w["date"] = pd.to_datetime(w["DATE"]).dt.date
    for c in ["SNOW", "SNWD", "PRCP", "TMAX", "TMIN", "AWND"]:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    w["TAVG"] = (w["TMAX"] + w["TMIN"]) / 2
    # 微量降雪（trace，属性首字母为 T）：数值记为 0，但单独标出
    w["snow_trace"] = w["SNOW_ATTRIBUTES"].fillna("").str.startswith("T") & (w["SNOW"] == 0)

    snow = w["SNOW"].fillna(0)
    snwd = w["SNWD"].fillna(0)
    prev_snow = snow.shift(1).fillna(0)

    # 各种"处理组"定义（True = 降雪影响日）
    w["snow_any"] = snow > 0                  # 主定义：当日有可测降雪
    w["snow_10mm"] = snow >= 10               # 当日降雪 ≥ 10 mm（约 0.4 英寸）
    w["snow_25mm"] = snow >= 25               # 当日降雪 ≥ 25 mm（约 1 英寸，较大降雪）
    w["snow_cover"] = snwd > 0                # 地面有积雪（不论当日是否下雪）
    w["snow_next_day"] = (prev_snow > 0) & (snow == 0)   # 雪后一天（当日不再下雪）

    # 对照组："干净"的非降雪日：当日无降雪、无微量降雪、地面无积雪、前一天也没下雪
    w["clean_control"] = (snow == 0) & (snwd == 0) & (~w["snow_trace"]) & (prev_snow == 0)
    w["rain_day"] = (w["PRCP"].fillna(0) > 0) & (snow == 0)
    w["temp_bin"] = pd.cut(w["TAVG"], TEMP_BINS).astype(str)
    w["snow_amount_bin"] = pd.cut(snow, [-1, 0, 9.9, 24.9, 1000],
                                  labels=["无", "<10mm", "10-25mm", "≥25mm"]).astype(str)
    keep = ["date", "SNOW", "SNWD", "PRCP", "TMAX", "TMIN", "TAVG", "AWND", "snow_trace",
            "snow_any", "snow_10mm", "snow_25mm", "snow_cover", "snow_next_day",
            "clean_control", "rain_day", "temp_bin", "snow_amount_bin"]
    return w[keep]


SNOW_DEFS = {
    "snow_any": "当日有降雪（>0 mm）",
    "snow_10mm": "当日降雪 ≥10 mm",
    "snow_25mm": "当日降雪 ≥25 mm",
    "snow_cover": "地面有积雪",
    "snow_next_day": "雪后一天",
}
