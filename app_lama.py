"""
Subsistem Dialog - SPK Pemilihan Produk Flash Sale (LightGBM + AHP-TOPSIS)
Jalankan: streamlit run app.py
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

from dss_core import (CRIT_NAMES, CRIT_TYPE, CRITERIA, STRATEGIES, ahp, critical_change,
                      margin_shift_bounds, run_decision, sensitivity_oat, strategy_matrix)

st.set_page_config(page_title="SPK Flash Sale", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load_data():
    tab = pd.read_csv("data/criteria.csv", dtype={"StockCode": str}).set_index("StockCode")
    ev = pd.read_csv("data/forecast_eval.csv")
    ft = pd.read_csv("data/forecast_test.csv", parse_dates=["week"], dtype={"StockCode": str})
    with open("data/model_summary.json") as f:
        ms = json.load(f)
    return tab, ev, ft, ms


tab, ev, ft, ms = load_data()

# Asumsi stok & biaya bisa diganti dengan data riil (upload CSV)
with st.sidebar.expander("Ganti data stok & biaya (opsional)"):
    st.caption("CSV kolom: StockCode, margin_rate (0-1), stock. Default = data simulasi.")
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        a = pd.read_csv(up, dtype={"StockCode": str}).set_index("StockCode")
        tab = tab.copy()
        for c in ("margin_rate", "stock"):
            if c in a:
                tab.loc[tab.index.intersection(a.index), c] = a[c]
        tab["unit_cost"] = tab["price"] * (1 - tab["margin_rate"])
        tab["margin_unit"] = tab["price"] - tab["unit_cost"]
        tab["weeks_cover"] = tab["stock"] / tab["forecast"]
        st.success("Data stok/biaya diperbarui.")

# ------------------------------------------------------------------ input manajer
st.sidebar.header("Parameter keputusan")
strategy = st.sidebar.selectbox("Strategi (bobot AHP)", STRATEGIES + ["Kustom"])
slots = st.sidebar.slider("Jumlah slot flash sale", 5, 50, 20, 1)
discount = st.sidebar.slider("Diskon flash sale (%)", 5, 60, 20, 5) / 100
_m_lo, _m_hi = margin_shift_bounds(tab)
margin_shift = st.sidebar.slider("Asumsi margin: geser (poin %)", _m_lo, _m_hi, 0, 1,
                                 help="What-if: semua margin produk digeser sebesar nilai ini "
                                      "(margin tiap produk dibatasi 1-95%)")
FILTERS = {"Tidak ada (hanya batas biaya pokok)": "none",
           "Buang produk yang omzetnya turun": "omzet",
           "Buang produk yang labanya turun": "laba"}
drop_neg = FILTERS[st.sidebar.radio("Batasan tambahan", list(FILTERS),
                                    help="Harga di atas biaya pokok belum menjamin flash sale menguntungkan. "
                                         "Opsi ini membuang produk yang dampaknya negatif.")]

# ------------------------------------------------------------------ bobot
if strategy == "Kustom":
    st.sidebar.caption("Isi matriks perbandingan berpasangan di tab 'Bobot AHP'.")
    if "custom_A" not in st.session_state:
        st.session_state.custom_A = strategy_matrix("Omzet")
    A = st.session_state.custom_A
    types = CRIT_TYPE["Omzet"]
else:
    A = strategy_matrix(strategy)
    types = CRIT_TYPE[strategy]
res_ahp = ahp(A)
weights = res_ahp["weights"]

result = run_decision(tab, weights, types, slots, discount, margin_shift, drop_neg)
t, sel, sm = result["table"], result["selected"], result["summary"]

st.title("SPK Pemilihan Produk Flash Sale")
st.caption(f"Peramalan minggu {ms['next_week']} ({ms['best_model']}) · Pembobotan AHP · Perankingan TOPSIS · "
           f"{len(tab)} produk alternatif")

if not res_ahp["consistent"]:
    st.error(f"Matriks AHP tidak konsisten (CR = {res_ahp['CR']:.3f} ≥ 0,10). Revisi penilaian.")

tabs = st.tabs(["Rekomendasi", "Bobot AHP", "Skenario", "Sensitivitas", "Peramalan", "Data kriteria"])

# ------------------------------------------------------------------ 1. Rekomendasi
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Produk terpilih", f"{sm['n_selected']} / {slots}")
    c[1].metric("Unit terjual", f"{sm['units_sale']:,.0f}",
                f"{sm['units_sale'] - sm['units_base']:+,.0f} vs tanpa flash sale")
    c[2].metric("Omzet (GBP)", f"{sm['rev_sale']:,.0f}", f"{sm['rev_sale'] - sm['rev_base']:+,.0f}")
    c[3].metric("Laba kotor (GBP)", f"{sm['profit_sale']:,.0f}",
                f"{sm['profit_sale'] - sm['profit_base']:+,.0f}")
    if sm["n_below_cost"]:
        st.info(f"{sm['n_below_cost']} produk dibuang karena harga diskon di bawah biaya pokok.")
    if drop_neg == "none" and sm["n_neg_rev_top"]:
        st.warning(f"{sm['n_neg_rev_top']} dari {slots} produk teratas diperkirakan MENURUNKAN omzet "
                   "(permintaannya kurang responsif terhadap diskon).")
    if drop_neg != "laba" and sm["n_neg_profit_top"]:
        st.warning(f"{sm['n_neg_profit_top']} dari {slots} produk teratas diperkirakan MENURUNKAN laba "
                   "(tambahan unit tidak menutup potongan harga). Pertimbangkan diskon lebih kecil "
                   "atau batasan 'Buang produk yang labanya turun'.")
    if sm["n_selected"] < slots:
        st.info(f"Hanya {sm['n_selected']} produk lolos batasan, sehingga {slots - sm['n_selected']} slot "
                "dibiarkan kosong (lebih baik daripada diisi produk yang merugikan).")
    show = sel.reset_index()[["rank", "Description", "score", "price", "price_sale",
                              "forecast", "units_sale", "d_rev", "d_profit"]]
    show.columns = ["#", "Produk", "Skor TOPSIS", "Harga", "Harga diskon",
                    "Prediksi (unit)", "Est. unit flash sale", "Δ Omzet", "Δ Laba"]
    neg = lambda v: "color: #c0392b" if v < 0 else "color: #1e8449"
    st.dataframe(show.style.map(neg, subset=["Δ Omzet", "Δ Laba"]).format({"Skor TOPSIS": "{:.3f}", "Harga": "{:.2f}", "Harga diskon": "{:.2f}",
                                    "Prediksi (unit)": "{:.0f}", "Est. unit flash sale": "{:.0f}",
                                    "Δ Omzet": "{:+.1f}", "Δ Laba": "{:+.1f}"}),
                 hide_index=True, width="stretch")
    st.download_button("Setujui & unduh daftar produk (CSV)", show.to_csv(index=False),
                       file_name="rekomendasi_flash_sale.csv")
    with st.expander("Peringkat lengkap semua alternatif"):
        full = t.reset_index()[["rank", "StockCode", "Description", "score", "D_plus", "D_minus",
                                "below_cost", "d_profit", "selected"]]
        st.dataframe(full, hide_index=True, width="stretch")

# ------------------------------------------------------------------ 2. Bobot AHP
with tabs[1]:
    if strategy == "Kustom":
        st.write("Isi segitiga atas (skala 1-9; pakai pecahan 1/3 = 0.333 bila kolom lebih penting).")
        ed = st.data_editor(st.session_state.custom_A.round(3), key="ahp_editor")
        M = ed.values.astype(float)
        for i in range(6):
            M[i, i] = 1
            for j in range(i + 1, 6):
                M[j, i] = 1 / M[i, j] if M[i, j] else 1
        st.session_state.custom_A = pd.DataFrame(M, index=CRITERIA, columns=CRITERIA)
    else:
        st.write(f"Matriks perbandingan berpasangan strategi **{strategy}**")
        st.dataframe(A.round(3), width="stretch")
    c = st.columns(3)
    c[0].metric("λ maks", f"{res_ahp['lambda_max']:.3f}")
    c[1].metric("CI", f"{res_ahp['CI']:.4f}")
    c[2].metric("CR", f"{res_ahp['CR']:.4f}", "konsisten" if res_ahp["consistent"] else "tidak konsisten")
    comp = pd.DataFrame({s: ahp(strategy_matrix(s))["weights"] for s in STRATEGIES})
    comp.index = [f"{k} {CRIT_NAMES[k]}" for k in comp.index]
    st.write("Perbandingan bobot ketiga strategi")
    st.bar_chart(comp, stack=False, horizontal=True, height=420)
    st.dataframe(comp.round(3), width="stretch")
    st.caption("Pada strategi Pengurangan Stok, C5 (tren) diperlakukan sebagai cost: produk yang "
               "penjualannya menurun lebih mendesak dihabiskan stoknya.")

# ------------------------------------------------------------------ 3. Skenario
with tabs[2]:
    st.write("Bandingkan beberapa skenario secara berdampingan (slot & margin mengikuti sidebar).")
    disc_list = st.multiselect("Diskon yang dibandingkan (%)", [10, 15, 20, 25, 30, 40, 50],
                               default=[10, 20, 30])
    rows = []
    for s in STRATEGIES:
        for d in disc_list:
            r = run_decision(tab, ahp(strategy_matrix(s))["weights"], CRIT_TYPE[s], slots,
                             d / 100, margin_shift, drop_neg)["summary"]
            rows.append({"Strategi": s, "Diskon %": d, "Produk": r["n_selected"],
                         "Δ Unit": r["units_sale"] - r["units_base"],
                         "Δ Omzet": r["rev_sale"] - r["rev_base"],
                         "Δ Laba": r["profit_sale"] - r["profit_base"],
                         "Stok habis %": 100 * r["stock_cleared_sale"]})
    sc = pd.DataFrame(rows)
    st.dataframe(sc.style.format({"Δ Unit": "{:+,.0f}", "Δ Omzet": "{:+,.0f}", "Δ Laba": "{:+,.0f}",
                                  "Stok habis %": "{:.1f}"}), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 4. Sensitivitas
with tabs[3]:
    st.write("**One-at-a-time**: bobot SATU kriteria dinaikkan/diturunkan, bobot lain disesuaikan "
             "proporsional agar total tetap 1. (Menaikkan semua bobot bersamaan tidak berpengaruh "
             "karena setelah normalisasi bobotnya kembali sama.)")
    oat = sensitivity_oat(tab, weights, types, slots)
    piv = oat.pivot(index="kriteria", columns="perubahan", values="produk_keluar_topN")
    piv.columns = [f"{int(c*100):+d}%" for c in piv.columns]
    piv.index = [f"{k} {CRIT_NAMES[k]} (w={weights[k]:.3f})" for k in piv.index]
    st.write(f"Jumlah produk yang keluar dari {slots} teratas:")
    st.dataframe(piv, width="stretch")
    if st.button("Hitung titik kritis (perubahan bobot minimum yang mengubah daftar)"):
        cc = critical_change(tab, weights, types, slots)
        cc = pd.DataFrame({
            "Kriteria": cc["kriteria"] + " " + cc["nama"],
            "Bobot": cc["bobot"].round(3),
            "Naik: relatif": cc["kritis_naik_%"].map(lambda v: "tidak berubah" if pd.isna(v) else f"+{v:.0f}%"),
            "Naik: absolut": cc["kritis_naik_abs"].map(lambda v: "-" if pd.isna(v) else f"+{v:.3f}"),
            "Turun: relatif": cc["kritis_turun_%"].map(lambda v: "tidak berubah" if pd.isna(v) else f"-{v:.0f}%"),
            "Turun: absolut": cc["kritis_turun_abs"].map(lambda v: "-" if pd.isna(v) else f"-{v:.3f}"),
        })
        st.dataframe(cc, hide_index=True, width="stretch")
        st.caption("'tidak berubah' = daftar tetap sama walau bobot diturunkan sampai 0 atau dinaikkan 3 kali.")

# ------------------------------------------------------------------ 5. Peramalan
with tabs[4]:
    st.write(f"Data uji: 12 minggu terakhir ({ms['test_weeks'][0]} s.d. {ms['test_weeks'][1]})")
    st.dataframe(ev.round(2), hide_index=True)
    st.caption(f"Metode terpilih ({ms['best_model']}) lebih akurat pada {ms['lgbm_better_products']} dari {len(tab)} produk.")
    code = st.selectbox("Lihat produk", tab.index,
                        format_func=lambda k: f"{k} - {tab.loc[k, 'Description']}")
    d = ft[ft["StockCode"] == code].set_index("week")[["qty", "pred_ma4", "pred_lgbm"]]
    d.columns = ["Aktual", "Moving Average 4", "Metode terpilih"]
    st.line_chart(d)

# ------------------------------------------------------------------ 6. Data
with tabs[5]:
    st.caption("Stok dan margin adalah DATA SIMULASI karena Online Retail II tidak memuat keduanya.")
    nice = tab.rename(columns={
        "Description": "Produk", "price": "Harga", "unit_cost": "Biaya pokok*", "margin_rate": "Margin %*",
        "stock": "Stok*", "forecast": "C1 Prediksi", "elasticity": "Elastisitas ε",
        "elasticity_abs": "C2 |ε|", "margin_unit": "C3 Margin/unit", "weeks_cover": "C4 Minggu stok",
        "trend": "C5 Tren %/mgg", "return_rate": "C6 Retur"}).rename_axis("Kode")
    st.dataframe(nice.round(3), width="stretch")
    st.caption("Kolom bertanda bintang adalah data simulasi.")
    corr = tab[["forecast", "elasticity_abs", "margin_unit", "weeks_cover", "trend", "return_rate"]].corr("spearman")
    corr.index = corr.columns = CRITERIA
    st.write("Korelasi Spearman antar kriteria")
    st.dataframe(corr.round(2), width="stretch")
