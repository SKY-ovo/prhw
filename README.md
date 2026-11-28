# 雪天骑行距离研究（prhw）

课程大作业：基于共享单车骑行数据，用 AI 辅助编程（Vibe Coding）做探索性数据分析，发现问题、提出假设并做实验验证。作业原文见 [docs/作业要求.md](docs/作业要求.md)。

## 研究问题

**在同一起点附近，降雪日的骑行是否更倾向于前往较近的还车站？**

假设：控制起点站、时段、星期几、气温、会员类型、车型后，降雪日骑行的起终点直线距离显著短于同季节、同气温区间的非降雪日。

**主要结论**：假设获得初步支持。原始差异约 -11%，大部分来自气温和人群构成；控制混杂后降雪日还车距离短约 1.8%（95% CI -2.9% ~ -0.6%，按日期聚类 p = 0.002；按天置换检验 p = 0.008）。效应集中在大雪日、电动车和周末，主要表现为长途骑行被缩短。详见 [docs/报告.md](docs/报告.md)。

## 如何运行

```bash
pip install -r requirements.txt
python src/run_all.py                       # 约 3 分钟：清洗 → 聚类 → 异常检测 → 探索 → 实验
jupyter notebook notebooks/analysis.ipynb   # 主 notebook，串起全部步骤并展示图表
```

只需要 11 月至次年 3 月的 10 个骑行 CSV 和 2 个天气 CSV。所有可调参数集中在 `src/config.py`。

## 代码结构

| 文件 | 内容 | 分析类型 |
|---|---|---|
| `src/config.py` | 路径、清洗阈值、降雪定义、实验参数 | |
| `src/weather.py` | 读取天气，构造 5 种降雪日定义和对照日 | 数据清洗 |
| `src/clean.py` | 清洗骑行记录、站点标准坐标、Haversine 距离、接上天气 | 数据清洗 |
| `src/cluster.py` | KMeans 把起点站聚成 60 个邻域 | 聚类 |
| `src/anomaly.py` | 孤立森林标记异常骑行 | 异常检测 |
| `src/eda.py` | 每日骑行量、距离分布、日度相关性、人群构成 | 统计分析、可视化、相关性分析 |
| `src/experiment.py` | 固定效应回归、按天置换检验、分层匹配、稳健性与安慰剂检验 | 验证实验 |
| `src/viz.py` | 统一绘图样式（自动选择系统中的中文字体） | |
| `src/run_all.py` | 一键运行全部步骤 | |
| `notebooks/analysis.ipynb` | 主 notebook（已执行，含全部输出） | |
| `outputs/figures/`、`outputs/tables/` | 全部图表和结果表 | |

## 数据

### 骑行数据 `data/drive/`

Divvy（芝加哥共享单车）公开骑行记录，2024-01 至 2025-12，每月一个 CSV（`YYYYMM-divvy-tripdata.csv`），共 24 个文件，约 2.2 GB。

| 字段 | 含义 |
|---|---|
| `ride_id` | 骑行 ID |
| `rideable_type` | 车型：`classic_bike` / `electric_bike`（可能还有 `electric_scooter`） |
| `started_at` / `ended_at` | 开始 / 结束时间（本地时间，毫秒精度） |
| `start_station_name` / `start_station_id` | 起点站（电动车可无桩停放，可能为空） |
| `end_station_name` / `end_station_id` | 还车站（可能为空） |
| `start_lat` / `start_lng` / `end_lat` / `end_lng` | 起终点坐标（无站点记录的坐标精度较低；终点坐标可能缺失） |
| `member_casual` | 用户类型：`member` 会员 / `casual` 散客 |

### 天气数据 `data/weather/`

NOAA GHCN-Daily，站点 USW00094846（芝加哥 O'Hare 国际机场），逐日数据，**公制单位**。

| 文件 | 时间范围 |
|---|---|
| `4430978.csv` | 2024-01-01 至 2024-12-31 |
| `4430977.csv` | 2025-01-01 至 2025-12-31 |

| 字段 | 含义（单位） |
|---|---|
| `SNOW` | 当日降雪量（mm） |
| `SNWD` | 积雪深度（mm） |
| `PRCP` | 降水量（mm） |
| `TMAX` / `TMIN` | 最高 / 最低气温（°C） |
| `AWND` | 日平均风速（m/s） |
| `TAVG` | 平均气温（本数据中为空，可用 (TMAX+TMIN)/2 代替） |
| `*_ATTRIBUTES` | NOAA 质量标记；`T` 表示微量（trace） |

`SNOW > 0` 的天数：2024 年 17 天，2025 年 31 天，全部落在 11 月至次年 3 月。

## 注意事项

- 降雪日全部集中在冬季，对照组应取**同季节**非降雪日，避免把季节效应当成降雪效应。
- 天气站在 O'Hare 机场，离市中心约 25 km，市区的降雪情况可能有出入，报告里要说明这一局限。
- 降雪的"影响日"值得斟酌：除了当日降雪，也可以考虑积雪深度 `SNWD > 0`，或者降雪后一天。
- 距离可以用起终点坐标算 Haversine 直线距离。需要剔除异常记录，例如时长过短或过长、坐标缺失或明显错误、起终点为同一站点。
- 原始骑行 CSV 共约 2.2 GB，不放进 git 仓库（见 `.gitignore`），需从 [Divvy 公开数据](https://divvy-tripdata.s3.amazonaws.com/index.html) 下载后放到 `data/drive/`。天气 CSV 很小，随仓库提交。清洗后的中间文件 `data/processed/` 由脚本生成，也不提交。

## 交付物

- [x] 代码：数据清洗、统计分析、可视化、聚类、异常检测、相关性分析（`src/`、`notebooks/analysis.ipynb`）
- [x] 验证实验：固定效应回归 + 按天置换检验 + 分层匹配，含稳健性与安慰剂检验（`src/experiment.py`）
- [x] PPT：14 页学术风格幻灯片，两张关键图为分层匹配后的距离差和稳健性检验（在 Claude 幻灯片中编辑，可导出 .pptx / PDF）
- [x] 完整报告：[docs/报告.md](docs/报告.md)
- [ ] AI 使用说明：[docs/AI使用说明.md](docs/AI使用说明.md)（初稿已写，标【待本人填写/确认】的地方需要本人补充）
