"""
Subsistem Model: AHP, TOPSIS, seleksi produk, estimasi dampak, analisis skenario & sensitivitas.
Dipakai oleh build_model.py (offline) dan app.py (Streamlit).
"""
import numpy as np
import pandas as pd

CRITERIA = ["C1", "C2", "C3", "C4", "C5", "C6"]
CRIT_NAMES = {
    "C1": "Prediksi Permintaan",
    "C2": "Elastisitas Harga",
    "C3": "Margin per Unit",
    "C4": "Ketersediaan Stok",
    "C5": "Tren Penjualan",
    "C6": "Tingkat Retur",
}
CRIT_COL = {  # kolom di tabel kriteria
    "C1": "forecast", "C2": "elasticity_abs", "C3": "margin_unit",
    "C4": "weeks_cover", "C5": "trend", "C6": "return_rate",
}

# --------------------------------------------------------------------------
# AHP: tiga strategi (perbaikan dari dosen)
# Matriks perbandingan berpasangan skala Saaty 1-9, urutan C1..C6.
# Hanya segitiga atas yang ditulis; segitiga bawah = kebalikannya.
# Nilai ini adalah penilaian ilustratif tim; idealnya diisi category manager.
# --------------------------------------------------------------------------
_UPPER = {
    # Omzet: prediksi permintaan (C1) paling penting, disusul elastisitas (C2) dan minggu persediaan (C4)
    "Omzet": {
        ("C1", "C2"): 2, ("C1", "C3"): 7, ("C1", "C4"): 3, ("C1", "C5"): 4, ("C1", "C6"): 4,
        ("C2", "C3"): 6, ("C2", "C4"): 2, ("C2", "C5"): 3, ("C2", "C6"): 3,
        ("C3", "C4"): 1/4, ("C3", "C5"): 1/3, ("C3", "C6"): 1/3,
        ("C4", "C5"): 2, ("C4", "C6"): 2,
        ("C5", "C6"): 1,
    },
    # Margin: margin per unit (C3) paling penting, disusul tingkat retur (C6) dan elastisitas (C2)
    "Margin": {
        ("C1", "C2"): 1/2, ("C1", "C3"): 1/5, ("C1", "C4"): 3, ("C1", "C5"): 2, ("C1", "C6"): 1/3,
        ("C2", "C3"): 1/4, ("C2", "C4"): 4, ("C2", "C5"): 3, ("C2", "C6"): 1/3,
        ("C3", "C4"): 7, ("C3", "C5"): 6, ("C3", "C6"): 2,
        ("C4", "C5"): 1/2, ("C4", "C6"): 1/5,
        ("C5", "C6"): 1/4,
    },
    # Pengurangan stok: minggu persediaan (C4) paling penting, disusul elastisitas (C2)
    "Pengurangan Stok": {
        ("C1", "C2"): 1/2, ("C1", "C3"): 3, ("C1", "C4"): 1/5, ("C1", "C5"): 2, ("C1", "C6"): 3,
        ("C2", "C3"): 5, ("C2", "C4"): 1/3, ("C2", "C5"): 3, ("C2", "C6"): 4,
        ("C3", "C4"): 1/7, ("C3", "C5"): 1/2, ("C3", "C6"): 1/3,
        ("C4", "C5"): 6, ("C4", "C6"): 6,
        ("C5", "C6"): 1,
    },
}
# Tipe kriteria per strategi. C5 (tren) dibalik menjadi cost pada strategi pengurangan stok:
# produk yang penjualannya menurun justru paling mendesak untuk dihabiskan stoknya.
CRIT_TYPE = {
    "Omzet":            {"C1": "benefit", "C2": "benefit", "C3": "benefit", "C4": "benefit", "C5": "benefit", "C6": "cost"},
    "Margin":           {"C1": "benefit", "C2": "benefit", "C3": "benefit", "C4": "benefit", "C5": "benefit", "C6": "cost"},
    "Pengurangan Stok": {"C1": "benefit", "C2": "benefit", "C3": "benefit", "C4": "benefit", "C5": "cost",    "C6": "cost"},
}
STRATEGIES = list(_UPPER.keys())

RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def pairwise_matrix(upper: dict, crit=CRITERIA) -> pd.DataFrame:
    n = len(crit)
    A = np.ones((n, n))
    for (a, b), v in upper.items():
        i, j = crit.index(a), crit.index(b)
        A[i, j] = v
        A[j, i] = 1 / v
    return pd.DataFrame(A, index=crit, columns=crit)


def strategy_matrix(name: str) -> pd.DataFrame:
    return pairwise_matrix(_UPPER[name])


def ahp(A: pd.DataFrame) -> dict:
    """Bobot dengan metode eigenvector utama + uji konsistensi."""
    M = A.values.astype(float)
    n = M.shape[0]
    vals, vecs = np.linalg.eig(M)
    k = np.argmax(vals.real)
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    lam = vals[k].real
    ci = (lam - n) / (n - 1)
    cr = ci / RI[n] if RI[n] else 0.0
    return {"weights": pd.Series(w, index=A.index), "lambda_max": lam, "CI": ci, "CR": cr,
            "consistent": cr < 0.10}


# --------------------------------------------------------------------------
# TOPSIS
# --------------------------------------------------------------------------
def topsis(X: pd.DataFrame, weights: pd.Series, types: dict) -> pd.DataFrame:
    """X: baris = alternatif, kolom = C1..C6 (nilai mentah)."""
    X = X[CRITERIA].astype(float)
    norm = np.sqrt((X ** 2).sum())
    R = X / norm.replace(0, 1)
    V = R * weights[CRITERIA]
    ideal_pos = pd.Series({c: V[c].max() if types[c] == "benefit" else V[c].min() for c in CRITERIA})
    ideal_neg = pd.Series({c: V[c].min() if types[c] == "benefit" else V[c].max() for c in CRITERIA})
    d_pos = np.sqrt(((V - ideal_pos) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - ideal_neg) ** 2).sum(axis=1))
    score = d_neg / (d_pos + d_neg + 1e-12)          # sama dengan notebook; cegah 0/0
    out = pd.DataFrame({"D_plus": d_pos, "D_minus": d_neg, "score": score})
    out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
    return out


# --------------------------------------------------------------------------
# Seleksi produk dan estimasi dampak
# --------------------------------------------------------------------------
TREND_SHIFT = 20.0   # C5 dibatasi +-20%, digeser +20 agar non-negatif sebelum normalisasi vektor (notebook)
MARGIN_MIN, MARGIN_MAX = 0.01, 0.95


def criteria_matrix(tab: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({c: tab[CRIT_COL[c]] for c in CRITERIA}, index=tab.index).astype(float)
    X["C5"] = X["C5"] + TREND_SHIFT
    return X


def margin_shift_bounds(tab: pd.DataFrame) -> tuple:
    """Rentang geser margin (poin %) yang masih berpengaruh. Di luar rentang ini SEMUA produk
    sudah mentok di batas margin 1% atau 95%, jadi hasilnya tidak berubah lagi."""
    lo = int(np.floor((MARGIN_MIN - tab["margin_rate"].max()) * 100))
    hi = int(np.ceil((MARGIN_MAX - tab["margin_rate"].min()) * 100))
    return min(lo, 0), max(hi, 0)


def margin_clipped(tab: pd.DataFrame, margin_shift_pp: float) -> tuple:
    """Jumlah produk yang mentok di batas bawah / atas setelah margin digeser."""
    m = tab["margin_rate"] + margin_shift_pp / 100
    return int((m < MARGIN_MIN).sum()), int((m > MARGIN_MAX).sum())


def apply_margin_shift(tab: pd.DataFrame, margin_shift_pp: float) -> pd.DataFrame:
    """Analisis what-if 'asumsi margin': geser margin semua produk sebesar x poin persen
    (dibatasi 1%-95% per produk)."""
    t = tab.copy()
    m = (t["margin_rate"] + margin_shift_pp / 100).clip(MARGIN_MIN, MARGIN_MAX)
    t["margin_rate"] = m
    t["unit_cost"] = t["price"] * (1 - m)
    t["margin_unit"] = t["price"] - t["unit_cost"]
    return t


def estimate_impact(tab: pd.DataFrame, discount: float) -> pd.DataFrame:
    """Unit, omzet, laba per produk dengan vs tanpa flash sale (minggu depan).
    Unit promo = prediksi x (1 - diskon)^elastisitas, dibatasi stok."""
    t = tab.copy()
    p_sale = t["price"] * (1 - discount)
    t["price_sale"] = p_sale
    t["units_base"] = np.minimum(t["forecast"], t["stock"])
    lift = (1 - discount) ** t["elasticity"]          # elasticity bernilai negatif
    t["units_sale"] = np.minimum(t["forecast"] * lift, t["stock"])
    t["rev_base"] = t["units_base"] * t["price"]
    t["rev_sale"] = t["units_sale"] * p_sale
    t["profit_base"] = t["units_base"] * (t["price"] - t["unit_cost"])
    t["profit_sale"] = t["units_sale"] * (p_sale - t["unit_cost"])
    t["d_units"] = t["units_sale"] - t["units_base"]
    t["d_rev"] = t["rev_sale"] - t["rev_base"]
    t["d_profit"] = t["profit_sale"] - t["profit_base"]
    t["below_cost"] = p_sale < t["unit_cost"]
    return t


def run_decision(tab: pd.DataFrame, weights: pd.Series, types: dict, slots: int,
                 discount: float, margin_shift_pp: float = 0.0,
                 filter_mode: str = "none") -> dict:
    """filter_mode: 'none' | 'omzet' (buang yang omzetnya turun) | 'laba' (buang yang labanya turun)"""
    """Alur slide 'Seleksi Produk dan Estimasi Dampak' langkah 2-4."""
    t = apply_margin_shift(tab, margin_shift_pp)
    ranking = topsis(criteria_matrix(t), weights, types)
    t = t.join(ranking)
    t = estimate_impact(t, discount)
    t = t.sort_values("score", ascending=False)
    feasible = ~t["below_cost"]
    if filter_mode == "omzet":
        feasible &= t["d_rev"] > 0
    elif filter_mode == "laba":
        feasible &= t["d_profit"] > 0
    t["eligible"] = feasible
    sel = t[feasible].head(slots)
    t["selected"] = t.index.isin(sel.index)
    summary = {
        "n_selected": len(sel),
        "n_below_cost": int(t["below_cost"].sum()),
        "n_neg_profit_top": int((t[~t["below_cost"]].head(slots)["d_profit"] <= 0).sum()),
        "n_neg_rev_top": int((t[~t["below_cost"]].head(slots)["d_rev"] <= 0).sum()),
        "units_base": sel["units_base"].sum(), "units_sale": sel["units_sale"].sum(),
        "rev_base": sel["rev_base"].sum(), "rev_sale": sel["rev_sale"].sum(),
        "profit_base": sel["profit_base"].sum(), "profit_sale": sel["profit_sale"].sum(),
        "stock_cleared_base": sel["units_base"].sum() / max(sel["stock"].sum(), 1),
        "stock_cleared_sale": sel["units_sale"].sum() / max(sel["stock"].sum(), 1),
    }
    return {"table": t, "selected": sel, "summary": summary}


def impact_range(tab: pd.DataFrame, selected_idx, discount: float, margin_shift_pp: float = 0.0) -> pd.DataFrame:
    """Rentang dampak bila permintaan jatuh di batas bawah / atas interval C1.
    Produk terpilih, stok, dan harga tetap; hanya prediksi permintaan yang diganti (notebook)."""
    if "forecast_lo" not in tab or len(selected_idx) == 0:
        return pd.DataFrame()
    base = apply_margin_shift(tab, margin_shift_pp).loc[list(selected_idx)]
    rows = []
    for label, col in (("Pesimis", "forecast_lo"), ("Dasar", "forecast"), ("Optimis", "forecast_hi")):
        t = base.copy()
        t["forecast"] = t[col]
        s = estimate_impact(t, discount)
        rows.append({"Skenario": label, "units": s["d_units"].sum(),
                     "d_rev": s["d_rev"].sum(), "d_profit": s["d_profit"].sum()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Analisis sensitivitas (perbaikan dari dosen)
# --------------------------------------------------------------------------
def perturb_weights(w: pd.Series, crit: str, pct: float) -> pd.Series:
    """One-at-a-time: ubah bobot satu kriteria sebesar pct (relatif), lalu sisa bobot
    diskalakan proporsional supaya total tetap 1.
    (Menaikkan SEMUA bobot dengan persentase sama tidak mengubah apa pun karena setelah
    dinormalisasi bobotnya kembali sama persis - itu sebabnya hasilnya identik.)"""
    w = w.copy()
    new = min(max(w[crit] * (1 + pct), 0.0), 1.0)
    others = w.drop(crit)
    rest = 1 - new
    w[others.index] = others / others.sum() * rest
    w[crit] = new
    return w


def _topn(tab, w, types, n):
    r = topsis(criteria_matrix(tab), w, types)
    return r, set(r.sort_values("score", ascending=False).head(n).index)


def sensitivity_oat(tab: pd.DataFrame, w: pd.Series, types: dict, top_n: int,
                    steps=(-0.20, -0.10, 0.10, 0.20)) -> pd.DataFrame:
    base_r, base_set = _topn(tab, w, types, top_n)
    rows = []
    for c in CRITERIA:
        for p in steps:
            w2 = perturb_weights(w, c, p)
            r, s = _topn(tab, w2, types, top_n)
            rho = base_r["score"].rank().corr(r["score"].rank())
            rows.append({
                "kriteria": c, "nama": CRIT_NAMES[c], "perubahan": p,
                "bobot_awal": w[c], "bobot_baru": w2[c],
                "produk_keluar_topN": len(base_set - s),
                "overlap_topN_%": 100 * len(base_set & s) / top_n,
                "spearman_rank": rho,
            })
    return pd.DataFrame(rows)


def critical_change(tab: pd.DataFrame, w: pd.Series, types: dict, top_n: int,
                    grid=np.round(np.arange(0.01, 3.01, 0.01), 2)) -> pd.DataFrame:
    """Perubahan relatif terkecil pada bobot tiap kriteria (naik dan turun) yang membuat
    anggota top-N berubah. Makin kecil angkanya, makin sensitif keputusan thd kriteria itu."""
    _, base_set = _topn(tab, w, types, top_n)
    rows = []
    for c in CRITERIA:
        res = {"kriteria": c, "nama": CRIT_NAMES[c], "bobot": w[c]}
        for direction, sign in (("naik", 1), ("turun", -1)):
            found = None
            for p in grid:
                if sign < 0 and p > 1:
                    break
                _, s = _topn(tab, perturb_weights(w, c, sign * p), types, top_n)
                if s != base_set:
                    found = p
                    break
            res[f"kritis_{direction}_%"] = None if found is None else round(100 * found)
            res[f"kritis_{direction}_abs"] = None if found is None else round(w[c] * found, 4)
        rows.append(res)
    return pd.DataFrame(rows)
