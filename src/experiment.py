"""验证实验：在控制起点、时段、星期、气温等混杂因素后，降雪日的还车距离是否更短。

三种互补的方法：
  A. 站点固定效应回归：log(距离) ~ 降雪 + 控制变量 + 起点站固定效应，标准误按日期聚类。
     系数 β 换算成百分比变化 exp(β)-1。按日期聚类是因为同一天的骑行共享天气，彼此不独立，
     真正的独立样本量是"天数"（48 个降雪日），不是几十万条骑行。
  B. 按天置换检验：用对照日拟合"正常情况下这单该骑多远"的模型，算出每天的平均残差；
     在同一年月内随机打乱"降雪日"标签 10000 次，看真实差异有多罕见。不依赖任何分布假设。
  C. 分层匹配比较：在"起点邻域 × 时段 × 周末 × 会员 × 车型 × 气温档"格子内，
     把对照日的骑行重新加权到与降雪日相同的构成，再直接比较两组的距离分布（用于画图）。

另做稳健性检验（换降雪定义、分车型/用户、剔除异常、剔除节假日、换成邻域固定效应）
和安慰剂检验（雪前一天、冬季降雨日）。

运行：python src/experiment.py
输出：outputs/tables/exp_*.csv、outputs/figures/07_*.png、08_*.png、09_*.png
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import (PROCESSED_DIR, TABLE_DIR, MAX_TAVG_COMMON_SUPPORT, N_PERMUTATIONS,
                    N_BOOTSTRAP, RANDOM_STATE)
from weather import SNOW_DEFS
import viz
import matplotlib.pyplot as plt

CAT_CONTROLS = ["hour_bin", "weekend", "member_casual", "rideable_type", "temp_bin", "ym",
                "holiday", "rain_day"]
NUM_CONTROLS = ["AWND"]


def load():
    df = pd.read_parquet(PROCESSED_DIR / "trips_clean.parquet")
    nb = pd.read_csv(PROCESSED_DIR / "station_neighborhoods.csv")[["start_station_name", "neighborhood"]]
    an = pd.read_parquet(PROCESSED_DIR / "anomaly_flags.parquet")[["ride_id", "iso_anomaly"]]
    df = df.merge(nb, on="start_station_name", how="left").merge(an, on="ride_id", how="left")
    df["AWND"] = df["AWND"].fillna(df["AWND"].median())
    # 前一天是否下雪 / 后一天是否下雪（用于"雪后一天"和安慰剂"雪前一天"）
    days = df.groupby("date")["SNOW"].first().sort_index()
    nxt = days.shift(-1).fillna(0)
    df["snow_tomorrow"] = df["date"].map(nxt) > 0
    return df


def control_mask(df, cold_only=True):
    m = df["clean_control"].astype(bool)
    if cold_only:
        m &= df["TAVG"] <= MAX_TAVG_COMMON_SUPPORT
    return m


def fe_regression(d, treat, outcome="log_dist", fe="start_station_name", controls=CAT_CONTROLS,
                  num_controls=NUM_CONTROLS):
    """一维固定效应（组内去均值）+ 分类控制变量哑变量，按日期聚类标准误。"""
    cc = [c for c in controls if d[c].nunique() > 1]
    X = (pd.get_dummies(d[cc].astype(str), drop_first=True, dtype=float) if cc
         else pd.DataFrame(index=d.index))
    X[treat] = d[treat].astype(float).values
    for c in num_controls:
        X[c] = d[c].values
    y = d[outcome].astype(float)
    g = d[fe].values
    Xd = X - X.groupby(g).transform("mean")
    yd = y - y.groupby(g).transform("mean")
    keep = Xd.std() > 1e-12
    res = sm.OLS(yd.values, Xd.loc[:, keep].values).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["date"])[0]})
    i = list(Xd.columns[keep]).index(treat)
    b, se = res.params[i], res.bse[i]
    return {"coef": b, "se": se, "ci_low": b - 1.96 * se, "ci_high": b + 1.96 * se, "p": res.pvalues[i],
            "n_trips": len(d), "n_treat_days": d.loc[d[treat], "date"].nunique(),
            "n_ctrl_days": d.loc[~d[treat], "date"].nunique()}


def subset(df, treat_col, extra=None, cold_only=True):
    t = df[treat_col].astype(bool)
    c = control_mask(df, cold_only)
    m = t | c
    if extra is not None:
        m &= extra
    d = df[m].copy()
    d["treat"] = d[treat_col].astype(bool)
    return d


# ------------------------------------------------------------------ A. 主回归 + 稳健性
def run_regressions(df):
    specs = []
    main = subset(df, "snow_any")
    specs.append(("主分析：当日有降雪 vs 冷对照日", "主分析", main, {}))
    specs.append(("对照日不限气温（无共同支撑）", "设计选择", subset(df, "snow_any", cold_only=False), {}))
    specs.append(("改用起点邻域固定效应", "设计选择", main, {"fe": "neighborhood"}))
    specs.append(("剔除孤立森林异常记录", "设计选择", main[~main["iso_anomaly"]], {}))
    specs.append(("剔除节假日", "设计选择", main[~main["holiday"]], {}))
    for k in ["snow_10mm", "snow_25mm", "snow_cover", "snow_next_day"]:
        specs.append((f"降雪定义：{SNOW_DEFS[k]}", "降雪定义", subset(df, k), {}))
    for col, val, lab in [("rideable_type", "classic_bike", "仅经典车"), ("rideable_type", "electric_bike", "仅电动车"),
                          ("member_casual", "member", "仅会员"), ("member_casual", "casual", "仅散客"),
                          ("weekend", False, "仅工作日"), ("weekend", True, "仅周末")]:
        specs.append((lab, "分组", main[main[col] == val], {}))
    # 安慰剂：雪前一天（当天无雪无积雪、第二天下雪）——如果"效应"来自降雪本身，这里应接近 0
    pl = df[control_mask(df)].copy()
    pl["treat"] = pl["snow_tomorrow"]
    specs.append(("安慰剂：雪前一天 vs 其他冷对照日", "安慰剂", pl, {}))
    # 冬季降雨日（非雪）vs 干燥冷对照日：区分"降雪"与"一般的降水/坏天气"
    rn = df[control_mask(df)].copy()
    rn["treat"] = rn["rain_day"]
    specs.append(("对比：冬季降雨日 vs 干燥冷对照日", "安慰剂", rn,
                  {"controls": [c for c in CAT_CONTROLS if c != "rain_day"]}))

    rows = []
    for name, grp, d, kw in specs:
        r = fe_regression(d, "treat", **kw)
        r.update({"spec": name, "group": grp})
        rows.append(r)
        print(f"{name:<28s} β={r['coef']:+.4f}  ({np.expm1(r['coef']):+.1%})  p={r['p']:.4f}  "
              f"降雪日={r['n_treat_days']} 对照日={r['n_ctrl_days']} 骑行={r['n_trips']:,}")
    out = pd.DataFrame(rows)
    for c in ["coef", "ci_low", "ci_high"]:
        out[c.replace("coef", "pct") if c == "coef" else "pct_" + c] = np.expm1(out[c])
    out.to_csv(TABLE_DIR / "exp_regressions.csv", index=False)

    # 次要指标：1 km 以内还车的概率（线性概率模型，单位：百分点）
    sec = fe_regression(main, "treat", outcome="near_1km")
    sec.update({"spec": "主分析，结果变量 = 1km 内还车", "group": "次要指标"})
    pd.DataFrame([sec]).to_csv(TABLE_DIR / "exp_secondary_near1km.csv", index=False)
    print(f"1km 内还车概率：{sec['coef']*100:+.2f} 个百分点 (95% CI {sec['ci_low']*100:+.2f}, "
          f"{sec['ci_high']*100:+.2f})  p={sec['p']:.4f}")

    # 剂量—反应：按降雪量分档
    dose = main.copy()
    rows = []
    for b in ["<10mm", "10-25mm", "≥25mm"]:
        d = dose[(dose["snow_amount_bin"] == b) | (~dose["treat"])].copy()
        r = fe_regression(d, "treat"); r["snow_bin"] = b; rows.append(r)
    dose_df = pd.DataFrame(rows)
    dose_df["pct"] = np.expm1(dose_df["coef"])
    dose_df["pct_ci_low"] = np.expm1(dose_df["ci_low"]); dose_df["pct_ci_high"] = np.expm1(dose_df["ci_high"])
    dose_df.to_csv(TABLE_DIR / "exp_dose_response.csv", index=False)
    print(dose_df[["snow_bin", "pct", "pct_ci_low", "pct_ci_high", "p", "n_treat_days"]].round(4).to_string(index=False))
    return out, sec, dose_df


# ------------------------------------------------------------------ B. 按天置换检验
def permutation_test(df):
    d = subset(df, "snow_any")
    ctrl = d[~d["treat"]]
    # 用对照日拟合"期望距离"模型（起点站固定效应 + 控制变量），再给所有骑行算残差
    X_all = pd.get_dummies(d[CAT_CONTROLS].astype(str), drop_first=True, dtype=float)
    X_all["AWND"] = d["AWND"].values
    y = d["log_dist"]
    st = d["start_station_name"]
    is_c = ~d["treat"].values
    # 组内去均值只用对照日的站点均值
    xm = X_all[is_c].groupby(st[is_c]).mean(); ym_ = y[is_c].groupby(st[is_c]).mean()
    Xd = X_all - xm.reindex(st).values
    yd = y - ym_.reindex(st).values
    ok = ~np.isnan(yd.values) & ~np.isnan(Xd.values).any(axis=1)
    beta = np.linalg.lstsq(Xd.values[ok & is_c], yd.values[ok & is_c], rcond=None)[0]
    resid = pd.Series(np.nan, index=d.index)
    resid[ok] = yd.values[ok] - Xd.values[ok] @ beta
    day = (pd.DataFrame({"date": d["date"], "ym": d["ym"], "treat": d["treat"], "r": resid})
           .dropna().groupby("date").agg(r=("r", "mean"), treat=("treat", "first"), ym=("ym", "first"),
                                          n=("r", "size")).reset_index())
    obs = day.loc[day["treat"], "r"].mean() - day.loc[~day["treat"], "r"].mean()
    rng = np.random.default_rng(RANDOM_STATE)
    groups = [g.index.values for _, g in day.groupby("ym")]
    t = day["treat"].values.copy(); r = day["r"].values
    null = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        tp = t.copy()
        for idx in groups:
            tp[idx] = rng.permutation(t[idx])
        null[i] = r[tp].mean() - r[~tp].mean()
    p_two = (np.sum(np.abs(null) >= abs(obs)) + 1) / (N_PERMUTATIONS + 1)
    p_one = (np.sum(null <= obs) + 1) / (N_PERMUTATIONS + 1)
    day.to_csv(TABLE_DIR / "exp_day_residuals.csv", index=False)
    res = {"obs_diff_log": obs, "obs_pct": np.expm1(obs), "p_two_sided": p_two, "p_one_sided_shorter": p_one,
           "n_snow_days": int(day["treat"].sum()), "n_ctrl_days": int((~day["treat"]).sum()),
           "n_perm": N_PERMUTATIONS}
    pd.DataFrame([res]).to_csv(TABLE_DIR / "exp_permutation.csv", index=False)
    print("置换检验：", {k: round(v, 5) if isinstance(v, float) else v for k, v in res.items()})

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.hist(null * 100, bins=60, color=viz.NEUTRAL, alpha=0.6, label="打乱标签后的差异（零假设分布）")
    ax.axvline(obs * 100, color=viz.SNOW, lw=2.5, label=f"真实差异 {obs*100:+.1f}（log 距离 ×100）")
    ax.set_xlabel("降雪日 - 对照日 的日均残差（log 距离 ×100 ≈ %）"); ax.set_ylabel("次数")
    ax.set_title(f"按天置换检验（{N_PERMUTATIONS:,} 次，单侧 p = {p_one:.4f}）"); ax.legend(loc="upper left", fontsize=9)
    ax = axes[1]
    rng2 = np.random.default_rng(1)
    for i, (lab, m, col) in enumerate([("对照日", ~day["treat"], viz.NOSNOW), ("降雪日", day["treat"], viz.SNOW)]):
        v = day.loc[m, "r"].values * 100
        ax.scatter(i + rng2.uniform(-0.18, 0.18, len(v)), v, s=np.clip(day.loc[m, "n"].values / 60, 8, 80),
                   color=col, alpha=0.75, edgecolor="white", linewidth=0.6)
        ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=viz.TEXT, lw=2.5)
        ax.text(i + 0.32, v.mean(), f"均值 {v.mean():+.1f}", va="center", fontsize=10, color=viz.TEXT)
    ax.axhline(0, color=viz.TEXT2, lw=1, ls=":")
    ax.set_xticks([0, 1], [f"对照日（{int((~day['treat']).sum())} 天）", f"降雪日（{int(day['treat'].sum())} 天）"])
    ax.set_xlim(-0.5, 1.8); ax.grid(axis="x", visible=False)
    ax.set_ylabel("当日平均残差（log 距离 ×100 ≈ %）")
    ax.set_title("每个点是一天：控制起点/时段/人群/气温后比预期远还是近")
    viz.save(fig, "08_permutation_test")
    return res, null, day


# ------------------------------------------------------------------ C. 分层匹配 + 加权分布
def matched_comparison(df):
    d = subset(df, "snow_any")
    cell_cols = ["neighborhood", "hour_bin", "weekend", "member_casual", "rideable_type", "temp_bin"]
    d["cell"] = d[cell_cols].astype(str).agg("|".join, axis=1)
    cnt = d.groupby(["cell", "treat"]).size().unstack(fill_value=0)
    both = cnt[(cnt[True] >= 1) & (cnt[False] >= 5)]
    d = d[d["cell"].isin(both.index)].copy()
    coverage = d["treat"].sum() / subset(df, "snow_any")["treat"].sum()
    # 对照组权重：使对照日在各格子中的构成与降雪日相同
    w_cell = (both[True] / both[True].sum()) / (both[False] / both[False].sum())
    d["w"] = np.where(d["treat"], 1.0, d["cell"].map(w_cell))
    s, c = d[d["treat"]], d[~d["treat"]]

    def wq(x, w, q):
        o = np.argsort(x); x, w = x[o], w[o]; cw = np.cumsum(w) / w.sum()
        return np.interp(q, cw, x)

    qs = [0.25, 0.5, 0.75]
    sq = [np.quantile(s["dist_km"], q) for q in qs]
    cq = [wq(c["dist_km"].values, c["w"].values, q) for q in qs]
    near_s = s["near_1km"].mean(); near_c = np.average(c["near_1km"], weights=c["w"])
    mean_diff = s["log_dist"].mean() - np.average(c["log_dist"], weights=c["w"])

    # 按天的整群自助法：给加权后的对数距离均值差构造置信区间
    rng = np.random.default_rng(RANDOM_STATE)
    s_day = s.groupby("date")["log_dist"].agg(["sum", "size"])
    c["wl"] = c["w"] * c["log_dist"]
    c_day = c.groupby("date").agg(wl=("wl", "sum"), w=("w", "sum"))
    boots = []
    for _ in range(N_BOOTSTRAP):
        bs = s_day.iloc[rng.integers(0, len(s_day), len(s_day))].sum()
        bc = c_day.iloc[rng.integers(0, len(c_day), len(c_day))].sum()
        boots.append(bs["sum"] / bs["size"] - bc["wl"] / bc["w"])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    res = {"n_cells": len(both), "snow_trip_coverage": coverage, "mean_logdiff": mean_diff,
           "pct": np.expm1(mean_diff), "pct_ci_low": np.expm1(lo), "pct_ci_high": np.expm1(hi),
           "median_snow_km": sq[1], "median_ctrl_weighted_km": cq[1],
           "q25_snow": sq[0], "q25_ctrl": cq[0], "q75_snow": sq[2], "q75_ctrl": cq[2],
           "near1km_snow": near_s, "near1km_ctrl_weighted": near_c}
    pd.DataFrame([res]).to_csv(TABLE_DIR / "exp_matched.csv", index=False)
    print("分层匹配：", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})

    # ---- 关键图 1：匹配后的距离分布 ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    bins = np.logspace(np.log10(0.1), np.log10(15), 36)
    ax.hist(c["dist_km"], bins=bins, weights=c["w"], density=True, histtype="stepfilled", alpha=0.25,
            color=viz.NOSNOW)
    ax.hist(c["dist_km"], bins=bins, weights=c["w"], density=True, histtype="step", lw=2, color=viz.NOSNOW,
            label=f"对照日（重新加权）中位数 {cq[1]:.2f} km")
    ax.hist(s["dist_km"], bins=bins, density=True, histtype="step", lw=2.2, color=viz.SNOW,
            label=f"降雪日 中位数 {sq[1]:.2f} km")
    ax.axvline(1.0, color=viz.TEXT2, lw=1, ls=":")
    ax.set_xscale("log"); viz.plain_log_ticks(ax)
    ax.set_xlabel("起终点直线距离（km，对数轴）"); ax.set_ylabel("密度")
    ax.set_title("同一起点邻域、同时段、同人群、同气温下的还车距离")
    ax.legend(loc="upper right", fontsize=9)
    ax = axes[1]
    qgrid = np.arange(0.05, 0.96, 0.05)
    sd = np.array([np.quantile(s["dist_km"], q) for q in qgrid])
    cd = np.array([wq(c["dist_km"].values, c["w"].values, q) for q in qgrid])
    rel = (sd / cd - 1) * 100
    ax.axhline(0, color=viz.TEXT2, lw=1)
    ax.plot(qgrid * 100, rel, color=viz.SNOW, marker="o", ms=5)
    ax.fill_between(qgrid * 100, rel, 0, color=viz.SNOW, alpha=0.12)
    ax.set_xlabel("分位数（%）"); ax.set_ylabel("降雪日相对对照日的距离差（%）")
    ax.set_title(f"各分位数都偏短，长距离一端更明显\n（均值 {res['pct']:+.1%}，95% CI {res['pct_ci_low']:+.1%} ~ {res['pct_ci_high']:+.1%}）",
                 fontsize=12)
    ax.set_ylim(min(rel.min() * 1.4, -1), max(1, rel.max() * 1.4))
    viz.save(fig, "07_key_matched_distance")
    return res


# ------------------------------------------------------------------ 逐步加入控制变量
def stepwise(df):
    """从未控制任何因素的原始差异开始，逐步加入控制变量，看差异如何缩小。"""
    full = subset(df, "snow_any", cold_only=False); full["const"] = 0
    cold = subset(df, "snow_any"); cold["const"] = 0
    steps = [
        ("① 原始差异（全部对照日）", full, "const", [], []),
        ("② 对照日只取 ≤5°C", cold, "const", [], []),
        ("③ + 气温档/年月/节假日/降雨/风速", cold, "const", ["temp_bin", "ym", "holiday", "rain_day"], ["AWND"]),
        ("④ + 时段/周末", cold, "const", ["temp_bin", "ym", "holiday", "rain_day", "hour_bin", "weekend"], ["AWND"]),
        ("⑤ + 会员类型/车型", cold, "const", CAT_CONTROLS, ["AWND"]),
        ("⑥ + 起点站固定效应（主分析）", cold, "start_station_name", CAT_CONTROLS, ["AWND"]),
    ]
    rows = []
    for name, d, fe, cc, nc in steps:
        r = fe_regression(d, "treat", fe=fe, controls=cc, num_controls=nc); r["step"] = name; rows.append(r)
        print(f"{name:<30s} {np.expm1(r['coef']):+.2%}  p={r['p']:.4f}")
    out = pd.DataFrame(rows)
    out["pct"] = np.expm1(out["coef"]); out["pct_ci_low"] = np.expm1(out["ci_low"]); out["pct_ci_high"] = np.expm1(out["ci_high"])
    out.to_csv(TABLE_DIR / "exp_stepwise.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    y = np.arange(len(out))[::-1]
    for yi, (_, row) in zip(y, out.iterrows()):
        col = viz.SNOW if yi == 0 else viz.NEUTRAL
        ax.plot([row["pct_ci_low"] * 100, row["pct_ci_high"] * 100], [yi, yi], color=col, lw=2)
        ax.scatter([row["pct"] * 100], [yi], color=col, s=55, zorder=3, edgecolor="white", linewidth=1)
        ax.text(row["pct"] * 100, yi + 0.22, f"{row['pct']*100:+.1f}%", ha="center", va="bottom",
                fontsize=10, color=viz.TEXT)
    ax.axvline(0, color=viz.TEXT2, lw=1)
    ax.set_yticks(y, out["step"]); ax.grid(axis="y", visible=False); ax.set_ylim(-0.5, len(out) - 0.2)
    ax.set_xlabel("降雪日还车距离的变化（%，95% CI，按日期聚类）")
    ax.set_title("原始差异大部分来自混杂：控制气温和人群后从 -11% 缩到 -2% 左右")
    viz.save(fig, "11_stepwise_controls")
    return out


def fig_forest(reg, dose):
    order = ["主分析", "设计选择", "降雪定义", "分组", "安慰剂"]
    r = reg.copy()
    r["g"] = pd.Categorical(r["group"], order, ordered=True)
    r = r.sort_values("g", kind="stable").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(r) + 1.6))
    y = np.arange(len(r))[::-1]
    for yi, (_, row) in zip(y, r.iterrows()):
        col = viz.SNOW if row["group"] != "安慰剂" else viz.NEUTRAL
        if row["group"] == "主分析":
            ax.axhspan(yi - 0.45, yi + 0.45, color="#e8f1fc", zorder=0)
        ax.plot([row["pct_ci_low"] * 100, row["pct_ci_high"] * 100], [yi, yi], color=col, lw=2)
        ax.scatter([row["pct"] * 100], [yi], color=col, s=45, zorder=3, edgecolor="white", linewidth=1)
        star = "***" if row["p"] < 0.001 else "**" if row["p"] < 0.01 else "*" if row["p"] < 0.05 else ""
        ax.text(4.2, yi, f"{row['pct']*100:+.1f}% {star}", va="center",
                fontsize=9, color=viz.TEXT)
    ax.axvline(0, color=viz.TEXT2, lw=1)
    ax.set_yticks(y, r["spec"]); ax.set_xlim(-8, 6)
    ax.set_xlabel("降雪日还车距离的变化（%，95% 置信区间，标准误按日期聚类）")
    ax.set_title("稳健性：换定义、换样本、换方法，降雪日的距离都更短；安慰剂接近 0")
    ax.grid(axis="y", visible=False)
    viz.save(fig, "09_key_robustness_forest")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(dose))
    ax.errorbar(x, dose["pct"] * 100, yerr=[(dose["pct"] - dose["pct_ci_low"]) * 100,
                                           (dose["pct_ci_high"] - dose["pct"]) * 100],
                fmt="o", color=viz.SNOW, ms=8, capsize=4, lw=2)
    for xi, (_, row) in zip(x, dose.iterrows()):
        ax.text(xi + 0.08, row["pct"] * 100, f"{row['pct']*100:+.1f}%\n({row['n_treat_days']} 天)", va="center",
                fontsize=9, color=viz.TEXT)
    ax.axhline(0, color=viz.TEXT2, lw=1)
    ax.set_xticks(x, ["降雪 <10mm", "10–25mm", "≥25mm"]); ax.set_xlim(-0.4, len(dose) - 0.3)
    ax.set_ylabel("还车距离变化（%）"); ax.set_title("剂量—反应：雪越大，距离是否越短")
    viz.save(fig, "10_dose_response")


def main():
    viz.setup()
    df = load()
    reg, sec, dose = run_regressions(df)
    perm, _, _ = permutation_test(df)
    matched = matched_comparison(df)
    stepwise(df)
    fig_forest(reg, dose)


if __name__ == "__main__":
    main()
