"""一键复现全部分析：清洗 → 聚类 → 异常检测 → 探索性分析 → 验证实验。

运行：python src/run_all.py   （在仓库根目录下，约 3 分钟）
"""
import time

import clean, cluster, anomaly, eda, experiment

for name, mod in [("数据清洗", clean), ("起点邻域聚类", cluster), ("异常检测", anomaly),
                  ("探索性分析", eda), ("验证实验", experiment)]:
    t = time.time()
    print(f"\n========== {name} ==========")
    mod.main()
    print(f"[{name}] 用时 {time.time() - t:.0f}s")
