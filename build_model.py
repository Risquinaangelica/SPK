"""
Tahap 2-3 (offline): peramalan permintaan, elastisitas, nilai kriteria C1-C6.
Mengikuti notebook SPK_Model.ipynb:
  - 9 kandidat metode (MA4, seasonal naive, ETS, 6 varian LightGBM) dievaluasi walk-forward
    (latih ulang tiap minggu) pada 8 minggu validasi dan 12 minggu uji
  - metode dipilih di VALIDASI: WAPE terendah di antara metode dengan |bias| <= 10%
  - C1 = metode terpilih dilatih ulang dengan seluruh data; rentang ketidakpastian dari
    LightGBM kuantil yang lebarnya dikalibrasi di validasi (cakupan >= 80%)
  - C2 = regresi log-log efek tetap + shrinkage per produk

Output: data/criteria.csv        tabel kriteria per produk (dibaca aplikasi)
        data/forecast_eval.csv   ringkasan semua kandidat metode
        data/forecast_test.csv   prediksi vs aktual per minggu uji
        data/assumptions.csv     margin & stok SIMULASI (ganti dengan data riil bila ada)
        data/criteria_corr.csv   korelasi Spearman antarkriteria
        data/model_summary.json  ringkasan untuk laporan & aplikasi

Jalankan: python build_model.py          (setelah prepare_data.py; +-4 menit)
          python build_model.py --tune   (tambah kandidat Tweedie hasil Optuna; +-8 menit lagi)
"""
import json
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.stats import linregress
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

warnings.filterwarnings("ignore")
SEED = 42
TEST_WEEKS, VAL_WEEKS_N = 12, 8
MAX_BIAS = 10.0            # aturan pemilihan: |bias validasi| maksimal 10%
TREND_WEEKS = 12

UK_HOLIDAYS = pd.to_datetime([
    "2009-12-25", "2009-12-28",
    "2010-01-01", "2010-04-02", "2010-04-05", "2010-05-03", "2010-05-31", "2010-08-30",
    "2010-12-27", "2010-12-28",
    "2011-01-03", "2011-04-22", "2011-04-25", "2011-04-29", "2011-05-02", "2011-05-30",
    "2011-08-29", "2011-12-26", "2011-12-27", "2012-01-02",
])

# ---------------------------------------------------------------- data
w = pd.read_csv("data/weekly_sales.csv", parse_dates=["week"], dtype={"StockCode": str})
prod = pd.read_csv("data/products.csv", dtype={"StockCode": str}).set_index("StockCode")
panel = w.rename(columns={"week": "WeekStart", "qty": "Quantity", "qty_raw": "Quantity_raw",
                          "price": "MedianPrice"})
CODES = sorted(prod.index)
last_week = panel["WeekStart"].max()
TEST_START = last_week - pd.Timedelta(weeks=TEST_WEEKS - 1)
VAL_START = TEST_START - pd.Timedelta(weeks=VAL_WEEKS_N)
TARGET_WEEK = last_week + pd.Timedelta(weeks=1)


# ---------------------------------------------------------------- fitur (semua hanya pakai data s.d. t-1)
def build_features(pnl):
    d = pnl.sort_values(["StockCode", "WeekStart"]).reset_index(drop=True).copy()
    d[["n_orders", "n_cust"]] = d[["n_orders", "n_cust"]].fillna(0)

    d["holiday_count"] = d["WeekStart"].map(
        lambda ws: int(((UK_HOLIDAYS >= ws) & (UK_HOLIDAYS <= ws + pd.Timedelta(days=6))).sum()))
    d["week_of_year"] = d["WeekStart"].dt.isocalendar().week.astype(int)
    d["month"] = d["WeekStart"].dt.month
    d["is_xmas_season"] = d["month"].isin([10, 11, 12]).astype(int)
    xmas = pd.to_datetime(d["WeekStart"].dt.year.astype(str) + "-12-25")
    wk = (xmas - d["WeekStart"]).dt.days / 7
    d["wk_to_xmas"] = np.where(wk < 0, wk + 52, wk)

    g = d.groupby("StockCode")["Quantity"]
    for lag in [1, 2, 3, 4, 52]:
        d[f"lag_{lag}"] = g.shift(lag)
    s1 = g.shift(1).groupby(d["StockCode"])
    d["roll_mean_4"] = s1.transform(lambda x: x.rolling(4, min_periods=1).mean())
    d["roll_mean_8"] = s1.transform(lambda x: x.rolling(8, min_periods=1).mean())
    d["roll_std_4"] = s1.transform(lambda x: x.rolling(4, min_periods=1).std()).fillna(0)
    d["roll_med_4"] = s1.transform(lambda x: x.rolling(4, min_periods=1).median())
    d["ewm_8"] = s1.transform(lambda x: x.ewm(span=8).mean())

    go = d.groupby("StockCode")["n_orders"]
    d["orders_lag1"] = go.shift(1)
    d["orders_rmean4"] = go.transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    d["cust_lag1"] = d.groupby("StockCode")["n_cust"].shift(1)

    gp = d.groupby("StockCode")["MedianPrice"]
    d["price_lag_1"] = gp.shift(1)
    d["price_roll_8"] = gp.transform(lambda x: x.shift(1).rolling(8, min_periods=1).mean())
    d["price_ratio_8"] = (d["price_lag_1"] / (d["price_roll_8"] + 1e-8)).fillna(1.0)

    d["StockCode_cat"] = pd.Categorical(d["StockCode"], categories=CODES)
    return d


FEATURES_BASE = ["StockCode_cat", "lag_1", "lag_2", "lag_3", "lag_4", "lag_52",
                 "roll_mean_4", "roll_mean_8", "roll_std_4",
                 "price_lag_1", "price_ratio_8", "week_of_year", "month", "is_xmas_season", "holiday_count"]
FEATURES_WF = ["StockCode_cat", "lag_1", "lag_2", "lag_3", "lag_4",
               "roll_mean_4", "roll_mean_8", "roll_std_4",
               "price_lag_1", "price_ratio_8", "is_xmas_season", "holiday_count"]
FEATURES_PLUS = FEATURES_BASE + ["orders_lag1", "orders_rmean4", "cust_lag1", "wk_to_xmas", "ewm_8", "roll_med_4"]

df_feat = build_features(panel)
df_model = df_feat.dropna(subset=["lag_1"]).copy()

# ---------------------------------------------------------------- kandidat metode
LGB_PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, deterministic=True, force_row_wise=True, n_jobs=2, verbosity=-1)


def wape(y, p):
    return float(np.sum(np.abs(np.asarray(y) - np.asarray(p))) / np.sum(np.abs(y)) * 100)


def lgb_method(features, objective="regression_l1", residual=False, params=None, **extra):
    """residual=True -> target = Quantity - roll_mean_4 (model versi lama)."""
    def fit_predict(hist, cur):
        y = hist["Quantity"] - hist["roll_mean_4"] if residual else hist["Quantity"]
        m = lgb.LGBMRegressor(**{**(params or LGB_PARAMS), "objective": objective, **extra})
        m.fit(hist[features], y)
        p = m.predict(cur[features])
        return p + cur["roll_mean_4"].values if residual else p
    return fit_predict


def ma4(hist, cur):
    return cur["roll_mean_4"].values


def seasonal_naive(hist, cur):
    return cur["lag_52"].fillna(cur["roll_mean_4"]).values


def ets_ses(hist, cur):
    out = []
    for code in cur["StockCode"]:
        y = hist.loc[hist["StockCode"] == code, "Quantity"].values.astype(float)
        try:
            out.append(SimpleExpSmoothing(y, initialization_method="estimated").fit().forecast(1)[0])
        except Exception:
            out.append(y[-4:].mean())
    return np.array(out)


def walk_forward(method, weeks):
    res = []
    for wk_ in weeks:
        hist = df_model[df_model["WeekStart"] < wk_]
        cur = df_model[df_model["WeekStart"] == wk_].copy()
        cur["pred"] = np.maximum(0, method(hist, cur))
        res.append(cur[["StockCode", "WeekStart", "Quantity", "Quantity_raw", "roll_mean_4", "pred"]])
    return pd.concat(res, ignore_index=True)


BASELINE, OLD = "MA4 (baseline)", "LGB residual, loss L2 (versi lama)"
METHODS = {
    BASELINE:                      ma4,
    "Seasonal Naive (lag 52)":     seasonal_naive,
    "Exponential Smoothing (ETS)": ets_ses,
    OLD:                           lgb_method(FEATURES_WF, "regression", residual=True),
    "LGB langsung, loss L2":       lgb_method(FEATURES_BASE, "regression"),
    "LGB langsung, loss L1":       lgb_method(FEATURES_BASE, "regression_l1"),
    "LGB langsung, loss Tweedie":  lgb_method(FEATURES_BASE, "tweedie", tweedie_variance_power=1.3),
    "LGB L1 + fitur pesanan":      lgb_method(FEATURES_PLUS, "regression_l1"),
    "LGB Tweedie + fitur pesanan": lgb_method(FEATURES_PLUS, "tweedie", tweedie_variance_power=1.5),
}
all_weeks = sorted(df_model["WeekStart"].unique())
VAL_WEEKS = [x for x in all_weeks if VAL_START <= x < TEST_START]
TEST_WEEKS_L = [x for x in all_weeks if x >= TEST_START]
print(f"Validasi {len(VAL_WEEKS)} minggu | Uji {len(TEST_WEEKS_L)} minggu | {len(METHODS)} kandidat")

VAL, TEST = {}, {}


def evaluate(methods):
    for name, fn in methods.items():
        t0 = time.time()
        VAL[name] = walk_forward(fn, VAL_WEEKS)
        TEST[name] = walk_forward(fn, TEST_WEEKS_L)
        print(f"  {name:45s} {time.time() - t0:5.0f} dtk")


evaluate(METHODS)
FN = dict(METHODS)

tuning = None
if "--tune" in sys.argv:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tune_start = VAL_START - pd.Timedelta(weeks=8)
    tr_t = df_model[df_model["WeekStart"] < tune_start]
    va_t = df_model[(df_model["WeekStart"] >= tune_start) & (df_model["WeekStart"] < VAL_START)]

    def objective(trial):
        p = dict(
            n_estimators=trial.suggest_int("n_estimators", 150, 1000),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 8, 64, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 150, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            tweedie_variance_power=trial.suggest_float("tweedie_variance_power", 1.1, 1.9),
        )
        m = lgb.LGBMRegressor(**{**LGB_PARAMS, **p, "objective": "tweedie"})
        m.fit(tr_t[FEATURES_PLUS], tr_t["Quantity"])
        return wape(va_t["Quantity"], np.maximum(0, m.predict(va_t[FEATURES_PLUS])))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial({k: LGB_PARAMS[k] for k in ["n_estimators", "learning_rate", "num_leaves",
                                                    "min_child_samples", "subsample", "colsample_bytree",
                                                    "reg_lambda"]}
                        | {"reg_alpha": 1e-3, "tweedie_variance_power": 1.5})
    study.optimize(objective, n_trials=60)
    tuned = {**LGB_PARAMS, **{k: v for k, v in study.best_params.items() if k != "tweedie_variance_power"}}
    tvp = study.best_params["tweedie_variance_power"]
    tuning = {"wape_awal": study.trials[0].value, "wape_terbaik": study.best_value,
              "params": study.best_params}
    print(f"Optuna: WAPE jendela tuning {study.trials[0].value:.2f}% -> {study.best_value:.2f}%")

    def seed_avg(features, params, tvp_, seeds=(1, 2, 3, 4, 5)):
        fns = [lgb_method(features, "tweedie", params={**params, "random_state": s_},
                          tweedie_variance_power=tvp_) for s_ in seeds]
        return lambda hist, cur: np.mean([f_(hist, cur) for f_ in fns], axis=0)

    NEW = {"LGB Tweedie + fitur pesanan (tuned)":
               lgb_method(FEATURES_PLUS, "tweedie", params=tuned, tweedie_variance_power=tvp),
           "LGB Tweedie + fitur pesanan (tuned, 5 seed)": seed_avg(FEATURES_PLUS, tuned, tvp)}
    evaluate(NEW)
    FN.update(NEW)


def per_item_mae(df):
    return df.assign(e=(df["Quantity"] - df["pred"]).abs()).groupby("StockCode")["e"].mean()


def bias_pct(df):
    return (df["pred"].sum() / df["Quantity"].sum() - 1) * 100


ma4_item = per_item_mae(TEST[BASELINE])
summary = pd.DataFrame({
    "WAPE_val_%":   {n: wape(VAL[n]["Quantity"], VAL[n]["pred"]) for n in VAL},
    "bias_val_%":   {n: bias_pct(VAL[n]) for n in VAL},
    "MAE":          {n: float((TEST[n]["Quantity"] - TEST[n]["pred"]).abs().mean()) for n in TEST},
    "WAPE_%":       {n: wape(TEST[n]["Quantity"], TEST[n]["pred"]) for n in TEST},
    "bias_%":       {n: bias_pct(TEST[n]) for n in TEST},
    "WAPE_total_mingguan_%": {n: wape(TEST[n].groupby("WeekStart")["Quantity"].sum(),
                                      TEST[n].groupby("WeekStart")["pred"].sum()) for n in TEST},
    "menang_vs_MA4": {n: int((per_item_mae(TEST[n]) < ma4_item).sum()) for n in TEST},
}).sort_values("WAPE_val_%")
ok = summary[summary["bias_val_%"].abs() <= MAX_BIAS]
BEST = ok["WAPE_val_%"].idxmin()
summary["lolos_bias"] = summary["bias_val_%"].abs() <= MAX_BIAS
summary["terpilih"] = summary.index == BEST
summary.rename_axis("model").reset_index().round(3).to_csv("data/forecast_eval.csv", index=False)
print(summary.round(2).to_string())
print(f"Metode terpilih: {BEST}")


# ---------------------------------------------------------------- uji signifikansi
def diebold_mariano(e_base, e_model):
    """H1: model lebih akurat dari pembanding. Loss = galat absolut mingguan, koreksi HLN (h=1)."""
    d = np.abs(e_base) - np.abs(e_model)
    n = len(d)
    hln = d.mean() / np.sqrt(np.var(d) / n) * np.sqrt((n - 1) / n)
    return float(hln), float(1 - stats.t.cdf(hln, df=n - 1))


def weekly_abs_err(df):
    return df.assign(e=(df["Quantity"] - df["pred"]).abs()).groupby("WeekStart")["e"].mean().values


sig = []
for base in [BASELINE, OLD]:
    if base == BEST:
        continue
    dm, p_dm = diebold_mariano(weekly_abs_err(TEST[base]), weekly_abs_err(TEST[BEST]))
    _, p_w = stats.wilcoxon(per_item_mae(TEST[base]), per_item_mae(TEST[BEST]), alternative="greater")
    sig.append({"pembanding": base, "DM_HLN": round(dm, 4), "p_DM": round(p_dm, 4),
                "p_wilcoxon": round(float(p_w), 4)})

ft = TEST[BEST][["StockCode", "WeekStart", "Quantity", "roll_mean_4", "pred"]].copy()
ft = ft.rename(columns={"WeekStart": "week", "Quantity": "qty", "roll_mean_4": "pred_ma4", "pred": "pred_lgbm"})
ft["pred_lama"] = TEST[OLD]["pred"].values
ft.to_csv("data/forecast_test.csv", index=False)

# ---------------------------------------------------------------- C1: prediksi minggu depan
future = pd.DataFrame({"StockCode": CODES, "WeekStart": TARGET_WEEK})
df_all = build_features(pd.concat([panel, future], ignore_index=True))
hist_all = df_all[(df_all["WeekStart"] < TARGET_WEEK) & df_all["lag_1"].notna()]
cur_next = df_all[df_all["WeekStart"] == TARGET_WEEK].copy()
cur_next["C1"] = np.maximum(0, FN[BEST](hist_all, cur_next))


def quantile_fit_predict(hist, cur, q):
    m = lgb.LGBMRegressor(**{**LGB_PARAMS, "objective": "quantile", "alpha": q})
    m.fit(hist[FEATURES_PLUS], hist["Quantity"])
    return np.maximum(0, m.predict(cur[FEATURES_PLUS]))


def interval_coverage(weeks, q_lo, q_hi):
    hit = []
    for wk_ in weeks:
        h_ = df_model[df_model["WeekStart"] < wk_]
        c_ = df_model[df_model["WeekStart"] == wk_]
        lo, hi = quantile_fit_predict(h_, c_, q_lo), quantile_fit_predict(h_, c_, q_hi)
        hit.append((c_["Quantity"].values >= lo) & (c_["Quantity"].values <= hi))
    return float(np.concatenate(hit).mean() * 100)


# lebar interval dipilih di VALIDASI: pasangan kuantil tersempit dengan cakupan >= 80%
Q_LO, Q_HI, cov_val = 0.05, 0.95, None
for q_lo, q_hi in [(0.10, 0.90), (0.075, 0.925), (0.05, 0.95)]:
    cov_val = interval_coverage(VAL_WEEKS, q_lo, q_hi)
    print(f"Kuantil {q_lo:.3f}-{q_hi:.3f}: cakupan validasi {cov_val:.1f}%")
    if cov_val >= 80:
        Q_LO, Q_HI = q_lo, q_hi
        break
cov_test = interval_coverage(TEST_WEEKS_L, Q_LO, Q_HI)
print(f"Dipakai kuantil {Q_LO}-{Q_HI} | cakupan uji {cov_test:.1f}%")
cur_next["C1_lo"] = np.minimum(quantile_fit_predict(hist_all, cur_next, Q_LO), cur_next["C1"])
cur_next["C1_hi"] = np.maximum(quantile_fit_predict(hist_all, cur_next, Q_HI), cur_next["C1"])
cur_next = cur_next.set_index("StockCode").loc[CODES]

# harga acuan = median 8 minggu terakhir
recent = panel[panel["WeekStart"] > last_week - pd.Timedelta(weeks=8)]
ref_price = recent.groupby("StockCode")["MedianPrice"].median()

# ---------------------------------------------------------------- C2: elastisitas harga
reg_df = panel.sort_values(["StockCode", "WeekStart"]).copy()
reg_df["q_lag1"] = reg_df.groupby("StockCode")["Quantity"].shift(1)
reg_df = reg_df[(reg_df["Quantity"] > 0) & (reg_df["q_lag1"] > 0) & (reg_df["MedianPrice"] > 0)].copy()
reg_df["ln_q"] = np.log(reg_df["Quantity"])
reg_df["ln_p"] = np.log(reg_df["MedianPrice"])
reg_df["ln_q_lag1"] = np.log(reg_df["q_lag1"])
reg_df["Q4"] = reg_df["WeekStart"].dt.month.isin([9, 10, 11]).astype(int)

cols_fe = ["ln_q", "ln_p", "ln_q_lag1", "Q4"]
within = reg_df[cols_fe] - reg_df.groupby("StockCode")[cols_fe].transform("mean")
fe_model = sm.OLS(within["ln_q"], within[["ln_p", "ln_q_lag1", "Q4"]]).fit(
    cov_type="cluster", cov_kwds={"groups": reg_df["StockCode"].astype("category").cat.codes})
eps_pooled = float(fe_model.params["ln_p"])
print(f"Elastisitas gabungan (efek tetap): {eps_pooled:.4f} (SE klaster {fe_model.bse['ln_p']:.4f})")

raw_eps = {}
for code, grp in reg_df.groupby("StockCode"):
    if len(grp) < 20 or grp["ln_p"].std() < 0.02:
        continue
    m_i = sm.OLS(grp["ln_q"], sm.add_constant(grp[["ln_p", "ln_q_lag1", "Q4"]])).fit(cov_type="HC1")
    raw_eps[code] = (m_i.params["ln_p"], m_i.bse["ln_p"])
est = pd.DataFrame(raw_eps, index=["eps", "se"]).T
var_prior = max(est["eps"].var() - (est["se"] ** 2).mean(), 0.01) if len(est) > 1 else 0.01

elasticity, n_fallback = {}, 0
for code in CODES:
    if code in est.index:
        wt = var_prior / (var_prior + est.loc[code, "se"] ** 2)
        e = wt * est.loc[code, "eps"] + (1 - wt) * eps_pooled
    else:
        e = eps_pooled
    if not (-4.0 <= e <= -0.1):     # di luar rentang wajar -> pakai gabungan (bukan dipotong)
        e = eps_pooled
        n_fallback += 1
    elasticity[code] = -abs(e)
elasticity = pd.Series(elasticity)

# ---------------------------------------------------------------- C5: tren 12 minggu terakhir
trend = {}
for code, grp in panel.groupby("StockCode"):
    y = grp.sort_values("WeekStart").tail(TREND_WEEKS)["Quantity"].values
    trend[code] = (float(np.clip(linregress(np.arange(len(y)), y).slope / y.mean() * 100, -20, 20))
                   if y.mean() > 0 else 0.0)
trend = pd.Series(trend)

# ---------------------------------------------------------------- C3, C4: SIMULASI (urutan & seed = notebook)
# Online Retail II tidak memuat biaya pokok maupun stok. Ganti data/assumptions.csv dengan data riil.
np.random.seed(SEED)
n = len(CODES)
margin_rate = np.random.uniform(0.20, 0.55, size=n)
weeks_cover = np.random.uniform(1.0, 10.0, size=n)
c1 = cur_next["C1"].values
stock = np.ceil(c1 * weeks_cover)
assump = pd.DataFrame({"StockCode": CODES, "margin_rate": margin_rate.round(4),
                       "weeks_cover": weeks_cover.round(3), "stock": stock.astype(int)})
assump.to_csv("data/assumptions.csv", index=False)

# ---------------------------------------------------------------- tabel kriteria
tab = pd.DataFrame(index=pd.Index(CODES, name="StockCode"))
tab["Description"] = prod["Description"].reindex(CODES)
tab["price"] = ref_price.reindex(CODES).round(4)
tab["margin_rate"] = margin_rate.round(4)
tab["unit_cost"] = (tab["price"] * (1 - tab["margin_rate"])).round(4)
tab["stock"] = stock.astype(int)
tab["forecast"] = c1.round(2)
tab["forecast_lo"] = cur_next["C1_lo"].values.round(2)
tab["forecast_hi"] = cur_next["C1_hi"].values.round(2)
tab["elasticity"] = elasticity.reindex(CODES).round(4)
tab["elasticity_abs"] = -tab["elasticity"]
tab["margin_unit"] = (tab["price"] - tab["unit_cost"]).round(4)
tab["weeks_cover"] = (tab["stock"] / (tab["forecast"] + 1e-8)).round(3)
tab["trend"] = trend.reindex(CODES).round(3)
tab["return_rate"] = prod["return_rate"].reindex(CODES)
tab.to_csv("data/criteria.csv")

crit_cols = ["forecast", "elasticity_abs", "margin_unit", "weeks_cover", "trend", "return_rate"]
corr = tab[crit_cols].corr("spearman")
corr.to_csv("data/criteria_corr.csv")

# kepentingan fitur model final (hanya bila metode terpilih LightGBM tunggal)
importance = {}
if BEST.startswith("LGB") and "5 seed" not in BEST:
    feats = FEATURES_PLUS if "pesanan" in BEST else FEATURES_WF if BEST == OLD else FEATURES_BASE
    obj = "tweedie" if "Tweedie" in BEST else "regression_l1" if "L1" in BEST else "regression"
    m_imp = lgb.LGBMRegressor(**{**LGB_PARAMS, "objective": obj}).fit(hist_all[feats], hist_all["Quantity"])
    importance = dict(sorted(zip(feats, m_imp.feature_importances_.tolist()), key=lambda x: -x[1]))

summary_json = {
    "val_weeks": [str(pd.Timestamp(VAL_WEEKS[0]).date()), str(pd.Timestamp(VAL_WEEKS[-1]).date())],
    "test_weeks": [str(pd.Timestamp(TEST_WEEKS_L[0]).date()), str(pd.Timestamp(TEST_WEEKS_L[-1]).date())],
    "next_week": str(TARGET_WEEK.date()),
    "n_candidates": len(summary),
    "selection_rule": f"WAPE validasi terendah di antara metode dengan |bias validasi| <= {MAX_BIAS:.0f}%",
    "best_model": BEST,
    "baseline_model": BASELINE,
    "best_wape_test": round(float(summary.loc[BEST, "WAPE_%"]), 3),
    "baseline_wape_test": round(float(summary.loc[BASELINE, "WAPE_%"]), 3),
    "lgbm_better_products": int(summary.loc[BEST, "menang_vs_MA4"]),
    "significance": sig,
    "interval_quantiles": [Q_LO, Q_HI],
    "interval_coverage_val": round(cov_val, 1),
    "interval_coverage_test": round(cov_test, 1),
    "forecast_total_next": round(float(c1.sum()), 1),
    "roll4_total_last": round(float(cur_next["roll_mean_4"].sum()), 1),
    "pooled_elasticity": round(eps_pooled, 4),
    "pooled_elasticity_se": round(float(fe_model.bse["ln_p"]), 4),
    "elasticity_own_estimate": int(len(est)),
    "elasticity_fallback": int(n_fallback),
    "feature_importance": importance,
    "tuning": tuning,
    "corr_C1_C5": round(float(corr.loc["forecast", "trend"]), 3),
}
with open("data/model_summary.json", "w") as fh:
    json.dump(summary_json, fh, indent=2, default=float)
print(json.dumps({k: v for k, v in summary_json.items() if k != "feature_importance"}, indent=2, default=float))
print(tab[crit_cols].describe().T[["min", "50%", "max", "mean"]].round(3))
