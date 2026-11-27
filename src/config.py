"""全局配置：路径、清洗阈值、降雪日定义。

所有"需要人来拍板"的参数都集中放在这里，方便在报告中说明，也方便做稳健性检验。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DRIVE_DIR = DATA_DIR / "drive"
WEATHER_DIR = DATA_DIR / "weather"
PROCESSED_DIR = DATA_DIR / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"

# 研究窗口：只用有可能降雪的季节（11 月至次年 3 月），对照组取同季节的非降雪日
WINTER_MONTHS = ["202401", "202402", "202403", "202411", "202412",
                 "202501", "202502", "202503", "202511", "202512"]

# ---- 清洗阈值 ----
MIN_DURATION_S = 60            # Divvy 官方也剔除 60 秒以内的骑行（多为误借/立刻还车）
MAX_DURATION_S = 3 * 3600      # 超过 3 小时视为异常（忘记还车、丢失等）
# 芝加哥服务区的粗略经纬度范围，用于剔除明显错误的坐标
LAT_RANGE = (41.60, 42.10)
LNG_RANGE = (-87.95, -87.50)
# 非真实骑行站点（仓库、维修点、测试点）
NON_PUBLIC_STATION_KEYWORDS = ["hubbard st depot", "mtv hubbard", "scooters classic",
                               "divvy", "warehouse", "test", "base - 2132"]
# 速度异常：按车型的物理上限（km/h），超过即视为记录错误
MAX_SPEED_KMH = {"classic_bike": 30.0, "electric_bike": 45.0}

# ---- 降雪日定义（主分析） ----
# 主定义：当日有可测降雪（SNOW > 0 mm）记为降雪日；
# 对照组：同季节、当日无降雪且地面无积雪（SNOW == 0 且 SNWD == 0）的日子；
# 两者之外的日子（无新雪但地面有积雪）在主分析中不参与比较，在稳健性检验中单独处理。
MAIN_SNOW_DEF = "snow_any"

# ---- 气温分档（°C，按日平均气温 (TMAX+TMIN)/2） ----
TEMP_BINS = [-30, -10, -5, 0, 5, 10, 30]

# ---- 时段分档（按开始小时） ----
HOUR_BINS = [0, 6, 10, 15, 19, 24]
HOUR_LABELS = ["夜间0-6", "早高峰6-10", "日间10-15", "晚高峰15-19", "晚间19-24"]

# ---- 起点邻域聚类 ----
N_NEIGHBORHOODS = 60
RANDOM_STATE = 42

# ---- 实验设计 ----
# 共同支撑：所有降雪日的日平均气温都 ≤ 5°C，而对照日里有近一半在 5°C 以上。
# 主分析只保留日平均气温 ≤ 5°C 的对照日，让两组在气温上可比，避免回归在没有降雪日的温度区间外推。
MAX_TAVG_COMMON_SUPPORT = 5.0
N_PERMUTATIONS = 10000
N_BOOTSTRAP = 1000
