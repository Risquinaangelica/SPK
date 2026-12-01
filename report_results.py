"""Kumpulkan angka hasil untuk laporan -> results/*.csv"""
import pandas as pd, numpy as np
from dss_core import *
tab = pd.read_csv("data/criteria.csv", dtype={"StockCode": str}).set_index("StockCode")
SLOTS, DISC = 20, 0.20
W = {s: ahp(strategy_matrix(s)) for s in STRATEGIES}
pd.DataFrame({s: {**W[s]["weights"].round(4).to_dict(), "lambda_max": round(W[s]["lambda_max"], 4),
                  "CI": round(W[s]["CI"], 4), "CR": round(W[s]["CR"], 4)} for s in STRATEGIES}).to_csv("results/ahp_weights.csv")
for s in STRATEGIES:
    strategy_matrix(s).round(3).to_csv(f"results/ahp_matrix_{s.replace(' ','_')}.csv")
tops, sums = {}, []
for s in STRATEGIES:
    r = run_decision(tab, W[s]["weights"], CRIT_TYPE[s], SLOTS, DISC)
    tops[s] = r["selected"]
    r["selected"].head(10).reset_index()[["rank","StockCode","Description","score","forecast","elasticity","margin_unit","weeks_cover","trend","return_rate","d_rev","d_profit"]].round(3).to_csv(f"results/top10_{s.replace(' ','_')}.csv", index=False)
for s in STRATEGIES:
    for d in (0.10, 0.20, 0.30):
        for neg in ("none", "omzet", "laba"):
            sm = run_decision(tab, W[s]["weights"], CRIT_TYPE[s], SLOTS, d, 0, neg)["summary"]
            sums.append({"strategi": s, "diskon": d, "filter_laba": neg, **{k: round(float(v), 3) for k, v in sm.items()}})
pd.DataFrame(sums).to_csv("results/scenarios.csv", index=False)
ov = pd.DataFrame([[len(set(tops[a].index) & set(tops[b].index)) for b in STRATEGIES] for a in STRATEGIES], index=STRATEGIES, columns=STRATEGIES)
ov.to_csv("results/overlap.csv")
# produk dg laba tambahan positif per diskon
pos = {d: int((estimate_impact(tab, d)["d_profit"] > 0).sum()) for d in (0.05, 0.10, 0.15, 0.20, 0.30)}
pd.Series(pos).to_csv("results/profit_positive_count.csv")
for s in STRATEGIES:
    o = sensitivity_oat(tab, W[s]["weights"], CRIT_TYPE[s], SLOTS)
    o.round(4).to_csv(f"results/oat_{s.replace(' ','_')}.csv", index=False)
    critical_change(tab, W[s]["weights"], CRIT_TYPE[s], SLOTS).to_csv(f"results/critical_{s.replace(' ','_')}.csv", index=False)
    # uji dosen: semua bobot +20% -> identik
    w2 = W[s]["weights"] * 1.2
    print(s, "semua +20% max selisih skor:", float((topsis(criteria_matrix(tab), w2 / w2.sum(), CRIT_TYPE[s]).score - topsis(criteria_matrix(tab), W[s]["weights"], CRIT_TYPE[s]).score).abs().max()))
# rentang dampak (pesimis / dasar / optimis) bila ramalan C1 meleset - notebook sel terakhir
rg = []
for s in STRATEGIES:
    r = impact_range(tab, tops[s].index, DISC)
    if not r.empty:
        rg.append(r.assign(strategi=s))
if rg:
    pd.concat(rg).round(2).to_csv("results/impact_range.csv", index=False)
    print(pd.concat(rg).round(0))
print(ov); print(pos)
print(pd.DataFrame(sums).query("filter_laba=='none'")[["strategi","diskon","units_base","units_sale","rev_base","rev_sale","profit_base","profit_sale"]])
print(pd.DataFrame(sums).query("filter_laba=='laba'")[["strategi","diskon","n_selected","rev_sale","rev_base","profit_sale","profit_base"]])
