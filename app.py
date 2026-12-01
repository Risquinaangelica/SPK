"""
Subsistem Dialog - SPK Pemilihan Produk Flash Sale (LightGBM + AHP-TOPSIS)
Jalankan: streamlit run app.py
Tampilan lama tersimpan di app_lama.py (logika perhitungan sama, di dss_core.py).
"""
import html
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from dss_core import (CRIT_NAMES, CRIT_TYPE, CRITERIA, STRATEGIES, ahp, critical_change, impact_range,
                      margin_clipped, margin_shift_bounds, run_decision, sensitivity_oat, strategy_matrix)

st.set_page_config(page_title="Perencana Flash Sale", layout="wide")

# ------------------------------------------------------------------ tampilan (latar putih, aksen ungu)
INK, MUTED, RULE, PAPER, PANEL = "#1B1430", "#6B6385", "#ECE8F3", "#FFFFFF", "#F5F2FA"
LINE = "#CFC6E3"                                   # garis bawah judul tabel
STICKER, UP, DOWN, DATA = "#C084FC", "#1B1430", "#D13A4B", "#C026D3"
SIDE_MUTED = "#A59CC0"                             # teks keterangan di sidebar gelap
GRAD = "linear-gradient(100deg, #7C3AED 0%, #C026D3 100%)"
GLOW = "0 6px 18px rgba(124, 58, 237, .28)"

st.markdown(f"""<style>
@font-face {{ font-family: 'Archivo'; src: url('app/static/Archivo.ttf') format('truetype');
  font-weight: 100 900; font-stretch: 62% 125%; font-display: swap; }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp td, .stApp th, [data-testid="stMarkdownContainer"] {{
  font-family: 'Archivo', system-ui, sans-serif; font-variant-numeric: tabular-nums; }}
.stApp {{ background:
  radial-gradient(900px 520px at 88% -8%, rgba(168, 85, 247, .10), transparent 62%),
  radial-gradient(700px 520px at 8% 108%, rgba(217, 70, 239, .06), transparent 60%), {PAPER}; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1240px; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* sidebar: panel input */
[data-testid="stSidebar"] {{ background: #1A1033; border-right: none;
  width: 300px !important; min-width: 300px !important; }}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top: 1.2rem; }}
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
  color: {SIDE_MUTED}; font-size: .82rem; font-weight: 550; }}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 1.05rem; }}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {{ border-color: #2E2550; }}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] input {{ color: #FFFFFF; font-weight: 600; }}
[data-testid="stSidebar"] [data-testid="stNumberInputStepDown"], [data-testid="stSidebar"] [data-testid="stNumberInputStepUp"] {{
  color: {STICKER}; }}
[data-testid="stSidebar"] [role="radiogroup"]:has(input[type="radio"]) {{ gap: .45rem; flex-direction: column; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {{ color: #FFFFFF; font-size: .9rem; font-weight: 550; }}
[data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stCaptionContainer"] p {{ color: #8C82AA; font-size: .78rem; }}
[data-testid="stSidebar"] [data-testid="stExpander"] details {{ border-color: #2E2550; border-radius: 8px; }}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p {{ color: #FFFFFF; font-size: .88rem; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: {SIDE_MUTED}; }}
[data-testid="stSidebar"] [role="radiogroup"], [data-testid="stSidebar"] [data-testid="stButtonGroup"] > div:last-child {{
  flex-wrap: nowrap; width: 100%; }}
[data-testid="stSidebar"] button:is([kind^="segmented_control"], [data-variant="segmented_control"]) {{
  flex: 1 1 auto; background: #251A44; border-color: #362A5E; padding: .3rem .3rem; min-height: 2.15rem; min-width: 0; }}
[data-testid="stSidebar"] button:is([kind^="segmented_control"], [data-variant="segmented_control"]) p {{
  font-size: .83rem; color: #FFFFFF; white-space: nowrap; overflow: visible; text-overflow: clip; }}
[data-testid="stSidebar"] button:is([kind^="segmented_control"], [data-variant="segmented_control"]):hover {{ border-color: #6D5BA8; }}
[data-testid="stSidebar"] button:is([kind="segmented_controlActive"], [data-variant="segmented_control"][aria-checked="true"]),
[data-testid="stSidebar"] button:is([kind="segmented_controlActive"], [data-variant="segmented_control"][aria-checked="true"]):is(:hover, :focus, :active) {{
  background: {GRAD} !important; border-color: transparent !important; box-shadow: {GLOW}; position: relative; z-index: 1; }}
[data-testid="stSidebar"] button:is([kind="segmented_controlActive"], [data-variant="segmented_control"][aria-checked="true"]) p {{
  color: #FFFFFF !important; font-weight: 650; }}

/* baris atas: nama aplikasi + navigasi */
.wordmark {{ font-stretch: 78%; font-weight: 760; font-size: 1.3rem; line-height: 1.1; padding-bottom: .35rem; color: {INK}; }}
.wordmark span {{ display: block; color: {MUTED}; font-stretch: 100%; font-weight: 450; font-size: .82rem; margin-top: .15rem; }}
.st-key-nav [role="radiogroup"] {{ justify-content: flex-end; flex-wrap: wrap; row-gap: .4rem; }}
@media (max-width: 900px) {{ .st-key-nav [role="radiogroup"] {{ justify-content: flex-start; }} }}
.st-key-nav button:is([kind^="segmented_control"], [data-variant="segmented_control"]) {{
  background: #FFFFFF; border: 1px solid {LINE}; padding: .35rem .95rem; min-height: 2.3rem; }}
.st-key-nav button:is([kind^="segmented_control"], [data-variant="segmented_control"]) p {{ font-size: .92rem; font-weight: 550; color: {MUTED}; }}
.st-key-nav button:is([kind^="segmented_control"], [data-variant="segmented_control"]):hover p {{ color: {INK}; }}
.st-key-nav button:is([kind="segmented_controlActive"], [data-variant="segmented_control"][aria-checked="true"]),
.st-key-nav button:is([kind="segmented_controlActive"], [data-variant="segmented_control"][aria-checked="true"]):is(:hover, :focus, :active) {{
  background: {GRAD} !important; border-color: transparent !important; box-shadow: {GLOW}; position: relative; z-index: 1; }}
.st-key-nav button:is([kind="segmented_controlActive"], [data-variant="segmented_control"][aria-checked="true"]) p {{ color: #FFFFFF !important; }}
.topline {{ border-bottom: 1px solid {RULE}; margin: .6rem 0 1.4rem; }}
.footnote {{ color: {MUTED}; font-size: .8rem; line-height: 1.45; margin: -.6rem 0 1.4rem; }}

/* hero */
.hero {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2rem; align-items: start; margin: 0 0 1.6rem; }}
.hero-week {{ color: {MUTED}; font-size: .95rem; margin-bottom: .5rem; }}
.hero h1 {{ font-stretch: 80%; font-weight: 720; font-size: clamp(2.3rem, 4.6vw, 3.5rem);
  line-height: 1.02; letter-spacing: 0; word-spacing: .03em; margin: 0 0 .9rem; padding: 0; color: {INK}; }}
.hero-line {{ font-size: 1.22rem; line-height: 1.45; max-width: 46rem; margin: 0; color: #3A3152; }}
.hero-line b {{ font-weight: 700; font-stretch: 85%; color: {INK}; }}
.tagwrap {{ filter: drop-shadow(0 10px 18px rgba(124, 58, 237, .30)); margin-top: 1.4rem; }}
.tag {{ position: relative; background: {GRAD}; color: #FFFFFF; padding: 1.05rem 1.5rem 1.05rem 2.6rem;
  clip-path: polygon(1.4rem 0, 100% 0, 100% 100%, 1.4rem 100%, 0 50%); transform: rotate(-4deg); min-width: 9.5rem; }}
.tag::before {{ content: ""; position: absolute; left: 1.05rem; top: 50%; width: .62rem; height: .62rem;
  margin-top: -.31rem; border-radius: 50%; background: {PAPER}; }}
.tag .pct {{ display: block; font-stretch: 62%; font-weight: 800; font-size: 3.4rem; line-height: .9; }}
.tag .lbl {{ display: block; font-size: .85rem; font-weight: 600; margin-top: .3rem; opacity: .92; }}

/* ringkasan dengan vs tanpa */
.ledger {{ border-collapse: collapse; font-size: .95rem; margin: 0 0 1.5rem; min-width: min(100%, 36rem); }}
.ledger th {{ color: {MUTED}; font-weight: 500; font-size: .82rem; text-align: right; padding: 0 0 .4rem 2.2rem;
  border-bottom: 1px solid {LINE}; }}
.ledger td {{ text-align: right; padding: .45rem 0 .45rem 2.2rem; border-bottom: 1px solid {RULE}; }}
.stApp table.ledger, .stApp table.tbl {{ border: none; width: auto; }}
.stApp table.ledger tr, .stApp table.tbl tr {{ background: transparent; border: none; }}
.stApp table.ledger th, .stApp table.ledger td, .stApp table.tbl th, .stApp table.tbl td {{
  border-top: none; border-left: none; border-right: none; background: transparent; }}
.ledger th:first-child, .ledger td:first-child {{ text-align: left; padding-left: 0; }}
.up {{ color: {UP}; }} .down {{ color: {DOWN}; }}

/* catatan */
.notes {{ margin: 0 0 1.8rem; padding: 0; list-style: none; max-width: 52rem; }}
.notes li {{ position: relative; padding: .15rem 0 .15rem 1.1rem; margin: .25rem 0; font-size: .95rem; line-height: 1.45; }}
.notes li::before {{ content: ""; position: absolute; left: 0; top: .62rem; width: .45rem; height: .45rem;
  background: {DOWN}; border-radius: 50%; }}
.notes li.info::before {{ background: {MUTED}; }}

/* daftar produk */
.shelf {{ overflow-x: auto; margin-bottom: 1rem; }}
.row {{ display: grid; grid-template-columns: 2.4rem minmax(15rem, 1.6fr) 8.5rem 10rem 6.5rem 6.5rem 8rem;
  column-gap: 1rem; align-items: center; padding: .62rem 0; border-bottom: 1px solid {RULE}; min-width: 900px; }}
.row.head {{ color: {MUTED}; padding: 0 0 .45rem; border-bottom: 1px solid {LINE}; align-items: end; }}
.row.head div {{ font-size: .8rem; line-height: 1.3; }}
.rk {{ font-stretch: 70%; font-weight: 700; font-size: 1.35rem; color: #A49CBC; }}
.pn {{ font-weight: 600; font-size: .98rem; line-height: 1.25; color: {INK}; }}
.pc {{ color: {MUTED}; font-size: .8rem; margin-top: .1rem; }}
.pr s {{ color: {MUTED}; font-size: .85rem; margin-right: .35rem; }}
.pr b {{ font-weight: 700; font-size: 1.05rem; color: {INK}; }}
.un {{ font-size: .95rem; }} .un span {{ color: {MUTED}; }}
.num {{ text-align: right; font-size: .95rem; }}
.sc {{ display: flex; align-items: center; gap: .5rem; font-size: .85rem; }}
.sc i {{ display: block; height: 4px; background: {GRAD}; border-radius: 2px; flex-shrink: 0; }}
.sc em {{ font-style: normal; color: {MUTED}; width: 2.6rem; }}

/* tabel umum */
.tbl {{ border-collapse: collapse; font-size: .92rem; margin: .3rem 0 1.2rem; }}
.tbl th {{ color: {MUTED}; font-weight: 500; font-size: .82rem; text-align: right; padding: .35rem .8rem;
  border-bottom: 1px solid {LINE}; }}
.tbl td {{ text-align: right; padding: .4rem .8rem; border-bottom: 1px solid {RULE}; }}
.tbl th:first-child, .tbl td:first-child {{ text-align: left; padding-left: 0; }}
.tbl td.heat {{ text-align: center; min-width: 3.4rem; }}
.lead {{ font-size: 1.05rem; line-height: 1.5; max-width: 50rem; margin: .6rem 0 1rem; color: #3A3152; }}
.lead b {{ color: {INK}; }}
.small {{ color: {MUTED}; font-size: .85rem; line-height: 1.45; max-width: 50rem; }}
h3.sec {{ font-size: 1.15rem; font-weight: 650; margin: 1.6rem 0 .3rem; padding: 0; color: {INK}; }}
.stDownloadButton button, .stButton button {{ border-radius: 8px; border: none; background: {GRAD};
  color: #FFFFFF; font-weight: 600; }}
.stDownloadButton button:hover, .stButton button:hover {{ box-shadow: {GLOW}; color: #FFFFFF; }}
.stDownloadButton button p, .stButton button p {{ color: #FFFFFF; }}
@media (max-width: 760px) {{
  .hero {{ grid-template-columns: 1fr; }} .tagwrap {{ justify-self: start; margin-top: 0; }}
  .ledger {{ font-size: .85rem; }} .ledger th, .ledger td {{ padding-left: .9rem; }}
}}
</style>""", unsafe_allow_html=True)

BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September",
         "Oktober", "November", "Desember"]


def num(v, dec=0):
    s = f"{abs(v):,.{dec}f}".replace(",", "#").replace(".", ",").replace("#", ".")
    return ("−" if v < 0 else "") + s


def gbp(v, dec=0, sign=False):
    s = "£" + num(abs(v), dec)
    if sign:
        return ("+" if v > 0 else "−" if v < 0 else "") + s
    return ("−" if v < 0 else "") + s


def cls(v):
    return "up" if v > 0 else "down" if v < 0 else ""


def nice_name(desc):
    t = str(desc).title()
    for w in (" Of ", " And ", " In ", " With ", " For ", " The "):
        t = t.replace(w, w.lower())
    return html.escape(t)


def frac(v):
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    inv = 1 / v
    if abs(inv - round(inv)) < 1e-6:
        return f"1/{int(round(inv))}"
    return num(v, 3)


def seg(label, options, default, key=None, **kw):
    """Tombol segmen yang selalu punya pilihan (kompatibel dengan Streamlit lama)."""
    try:
        v = st.segmented_control(label, options, default=default, required=True, key=key, **kw)
    except TypeError:                       # Streamlit versi lama: tanpa required / width
        kw.pop("width", None)
        v = st.segmented_control(label, options, default=default, key=key, **kw)
    return default if v is None else v


def show(markup):
    st.markdown(markup, unsafe_allow_html=True)


def table(df, heat=None, heat_max=None, fmt=None):
    """DataFrame -> tabel HTML sederhana. heat: kolom yang diberi gradasi."""
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            txt = fmt[c](v) if c in fmt else (v if isinstance(v, str) else num(v, 2) if isinstance(v, float) else str(v))
            if heat and c in heat:
                a = 0 if heat_max == 0 else float(v) / heat_max
                color = PAPER if a > .55 else INK
                cells.append(f'<td class="heat" style="background:rgba(124,58,237,{a*.85:.2f});'
                             f'color:{"#FFFFFF" if a > .5 else INK}">{txt}</td>')
            else:
                cells.append(f"<td>{txt}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    show(f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>')


def chart_style(ch):
    return (ch.configure(font="Archivo", background="transparent")
              .configure_view(stroke=None)
              .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=RULE, domainColor=RULE,
                              tickColor=RULE, labelFontSize=12, titleFontSize=12, titleFontWeight=500)
              .configure_legend(labelColor=INK, titleColor=MUTED, labelFontSize=12, orient="top",
                                title=None, symbolStrokeWidth=3))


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

# ------------------------------------------------------------------ sidebar: input manajer
SHORT = {"Omzet": "Omzet", "Margin": "Margin", "Pengurangan Stok": "Stok", "Kustom": "Kustom"}
FILTERS = {"none": "Di atas modal", "omzet": "Omzet tidak turun", "laba": "Laba tidak turun"}
FILTER_NOTE = {"none": "Harga diskon ≥ biaya pokok",
               "omzet": "Dan omzetnya naik saat didiskon",
               "laba": "Dan labanya naik saat didiskon"}
with st.sidebar:
    strategy = seg("Strategi", STRATEGIES + ["Kustom"], "Omzet", key="strategi", width="stretch",
                   format_func=lambda v: SHORT[v],
                   help="Menentukan bobot kriteria (AHP). Stok = pengurangan stok. "
                        "Kustom = isi matriks sendiri di halaman Bobot.")
    slots = int(st.number_input("Jumlah slot", min_value=5, max_value=50, value=20, step=1))
    discount = seg("Diskon (%)", [10, 15, 20, 25, 30, 40, 50], 20, key="diskon", width="stretch",
                   format_func=str) / 100
    drop_neg = st.radio("Syarat produk", list(FILTERS), index=0, key="batasan",
                        format_func=lambda v: FILTERS[v],
                        captions=[FILTER_NOTE[k] for k in FILTERS],
                        help="Syarat yang harus dipenuhi produk agar boleh masuk slot, di luar peringkat "
                             "TOPSIS. Makin ketat syaratnya, makin sedikit produk yang lolos.")
    with st.expander("Lanjutan"):
        margin_box = st.container()          # diisi setelah data unggahan dibaca (batasnya ikut data)
        up = st.file_uploader("Data stok dan biaya (CSV)", type="csv",
                              help="Kolom: StockCode, margin_rate (0–1), stock. Menggantikan data simulasi.")
        if up is not None:
            a = pd.read_csv(up, dtype={"StockCode": str}).set_index("StockCode")
            tab = tab.copy()
            for c in ("margin_rate", "stock"):
                if c in a:
                    tab.loc[tab.index.intersection(a.index), c] = a[c]
            tab["unit_cost"] = tab["price"] * (1 - tab["margin_rate"])
            tab["margin_unit"] = tab["price"] - tab["unit_cost"]
            tab["weeks_cover"] = tab["stock"] / tab["forecast"]
            st.caption(f"Memakai {up.name}.")
    with margin_box:
        m_lo, m_hi = margin_shift_bounds(tab)
        if "margin_shift" in st.session_state:          # data diganti -> jaga nilai tetap di rentang baru
            st.session_state.margin_shift = int(np.clip(st.session_state.margin_shift, m_lo, m_hi))
        else:
            st.session_state.margin_shift = 0
        margin_shift = int(st.number_input(
            "Geser asumsi margin (poin %)", min_value=m_lo, max_value=m_hi, step=1,
            key="margin_shift",
            help=f"Uji bagaimana jika margin semua produk lebih tinggi atau lebih rendah. "
                 f"Margin tiap produk dibatasi 1–95%; rentang {m_lo} s.d. +{m_hi} poin adalah batas "
                 f"di mana geseran masih mengubah hasil."))
        n_floor, n_ceil = margin_clipped(tab, margin_shift)
        if n_floor or n_ceil:
            st.caption(f"{n_floor + n_ceil} produk mentok di batas margin "
                       f"{'1%' if n_floor else '95%'}, jadi geserannya tidak penuh untuk produk itu.")

# ------------------------------------------------------------------ hitung
if strategy == "Kustom":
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

wk0 = pd.Timestamp(ms["next_week"])
wk1 = wk0 + pd.Timedelta(days=6)
week_txt = (f"{wk0.day}–{wk1.day} {BULAN[wk1.month - 1]} {wk1.year}" if wk0.month == wk1.month
            else f"{wk0.day} {BULAN[wk0.month - 1]} – {wk1.day} {BULAN[wk1.month - 1]} {wk1.year}")

PAGES = ["Rekomendasi", "Bobot", "Skenario", "Sensitivitas", "Peramalan", "Data"]
top_l, top_r = st.columns([1, 2.6], vertical_alignment="bottom")
with top_l:
    show('<div class="wordmark">Perencana Flash Sale<span>LightGBM, AHP, dan TOPSIS</span></div>')
with top_r:
    page = seg("Halaman", PAGES, "Rekomendasi", key="nav", label_visibility="collapsed")
show('<div class="topline"></div>')

# ------------------------------------------------------------------ 1. Rekomendasi
if page == "Rekomendasi":
    n = sm["n_selected"]
    d_rev = sm["rev_sale"] - sm["rev_base"]
    d_pro = sm["profit_sale"] - sm["profit_base"]
    d_unit = sm["units_sale"] - sm["units_base"]
    if n:
        verb = lambda v: "naik" if v >= 0 else "turun"
        link = "dan" if (d_rev >= 0) == (d_pro >= 0) else "tetapi"
        line = (f"Omzet {verb(d_rev)} <b>{gbp(abs(d_rev))}</b> {link} laba kotor {verb(d_pro)} "
                f"<b>{gbp(abs(d_pro))}</b> dibanding minggu tanpa flash sale.")
        title = f"{n} produk untuk slot flash sale"
    else:
        line = "Tidak ada produk yang memenuhi syarat. Kecilkan diskon atau pilih syarat yang lebih longgar di panel kiri."
        title = "Belum ada produk yang layak"
    show(f'<div class="hero"><div><div class="hero-week">Minggu {week_txt}, strategi {strategy.lower()}</div>'
         f'<h1>{title}</h1><p class="hero-line">{line}</p></div>'
         f'<div class="tagwrap"><div class="tag" role="img" aria-label="Diskon {int(discount*100)} persen">'
         f'<span class="pct">{int(discount*100)}%</span><span class="lbl">diskon flash sale</span></div></div></div>')

    if n:
        rows = [("Unit terjual", sm["units_base"], sm["units_sale"], lambda v: num(v), lambda v: ("+" if v > 0 else "") + num(v)),
                ("Omzet", sm["rev_base"], sm["rev_sale"], gbp, lambda v: gbp(v, sign=True)),
                ("Laba kotor", sm["profit_base"], sm["profit_sale"], gbp, lambda v: gbp(v, sign=True))]
        cells = ['<tr><th></th><th>Tanpa flash sale</th><th>Dengan flash sale</th><th>Selisih</th></tr>']
        for lab, b, s, f, fd in rows:
            cells.append(f'<tr><td>{lab}</td><td>{f(b)}</td><td>{f(s)}</td>'
                         f'<td class="{cls(s - b)}">{fd(s - b)}</td></tr>')
        show(f'<table class="ledger">{"".join(cells)}</table>')
        show('<p class="footnote">Stok dan biaya pokok memakai data simulasi. Unggah data asli lewat '
             'Lanjutan di panel kiri.</p>')

    notes = []
    if not res_ahp["consistent"]:
        notes.append(("", f"Penilaian bobot tidak konsisten (CR {num(res_ahp['CR'], 3)}, batasnya 0,10). "
                          "Perbaiki matriks di halaman Bobot sebelum memakai hasil ini."))
    neg_rev, neg_pro = int((sel["d_rev"] <= 0).sum()), int((sel["d_profit"] <= 0).sum())
    if neg_rev and drop_neg == "none":
        notes.append(("", f"{neg_rev} produk di daftar ini justru menurunkan omzet karena pembelinya kurang "
                          "responsif terhadap diskon."))
    if neg_pro and drop_neg != "laba":
        notes.append(("", f"{neg_pro} produk di daftar ini menurunkan laba karena tambahan unit tidak menutup "
                          "potongan harga. Kecilkan diskon atau pilih syarat Laba tidak turun."))
    if sm["n_below_cost"]:
        notes.append(("info", f"{sm['n_below_cost']} produk tidak bisa ikut karena harga diskonnya di bawah "
                              "biaya pokok."))
    if 0 < n < slots:
        notes.append(("info", f"{slots - n} slot dibiarkan kosong karena tidak ada produk lain yang lolos "
                              "syarat."))
    if notes:
        show('<ul class="notes">' + "".join(f'<li class="{c}">{html.escape(m)}</li>' for c, m in notes) + "</ul>")

    if n:
        out = ['<div class="shelf"><div class="row head"><div>#</div><div>Produk</div><div>Harga</div>'
               '<div>Unit minggu depan<br>tanpa → dengan diskon</div><div class="num">Selisih omzet</div>'
               '<div class="num">Selisih laba</div><div>Skor TOPSIS</div></div>']
        for code_, r in sel.iterrows():
            out.append(
                f'<div class="row"><div class="rk">{int(r["rank"])}</div>'
                f'<div><div class="pn">{nice_name(r["Description"])}</div><div class="pc">{code_}</div></div>'
                f'<div class="pr"><s>{gbp(r["price"], 2)}</s><b>{gbp(r["price_sale"], 2)}</b></div>'
                f'<div class="un"><span>{num(r["units_base"])} →</span> {num(r["units_sale"])}</div>'
                f'<div class="num {cls(r["d_rev"])}">{gbp(r["d_rev"], sign=True)}</div>'
                f'<div class="num {cls(r["d_profit"])}">{gbp(r["d_profit"], sign=True)}</div>'
                f'<div class="sc"><em>{num(r["score"], 3)}</em><i style="width:{r["score"]*4.4:.2f}rem"></i></div></div>')
        out.append("</div>")
        show("".join(out))

        export = sel.reset_index()[["rank", "StockCode", "Description", "score", "price", "price_sale",
                                    "forecast", "units_sale", "d_rev", "d_profit"]]
        export.columns = ["peringkat", "kode", "produk", "skor_topsis", "harga", "harga_diskon",
                          "prediksi_unit", "est_unit_flash_sale", "selisih_omzet", "selisih_laba"]
        st.download_button("Unduh daftar produk (CSV)", export.to_csv(index=False),
                           file_name="rekomendasi_flash_sale.csv")

    with st.expander(f"Peringkat semua {len(t)} produk"):
        full = t.reset_index()[["rank", "StockCode", "Description", "score", "D_plus", "D_minus",
                                "d_profit", "below_cost", "selected"]]
        full.columns = ["Peringkat", "Kode", "Produk", "Skor", "D+", "D−", "Selisih laba",
                        "Di bawah biaya pokok", "Terpilih"]
        st.dataframe(full.round(3), hide_index=True)

# ------------------------------------------------------------------ 2. Bobot kriteria
if page == "Bobot":
    cr_ok = res_ahp["consistent"]
    top = weights.idxmax()
    show(f'<p class="lead">Pada strategi {strategy.lower()}, kriteria terpenting adalah '
         f'<b>{CRIT_NAMES[top].lower()}</b> dengan bobot {num(weights[top]*100, 1)}%. '
         f'Rasio konsistensi (CR) {num(res_ahp["CR"], 3)}, '
         f'{"di bawah batas 0,10 sehingga penilaiannya konsisten" if cr_ok else "melebihi batas 0,10 sehingga penilaian perlu diperbaiki"}.</p>')

    show('<h3 class="sec">Matriks perbandingan berpasangan</h3>')
    if strategy == "Kustom":
        show('<p class="small">Isi segitiga kanan atas dengan skala Saaty 1–9. Jika kriteria di kolom lebih '
             'penting, tulis pecahan (misalnya 0,333 untuk 1/3). Segitiga bawah dihitung otomatis.</p>')
        ed = st.data_editor(st.session_state.custom_A.round(3), key="ahp_editor")
        M = ed.values.astype(float)
        for i in range(6):
            M[i, i] = 1
            for j in range(i + 1, 6):
                M[j, i] = 1 / M[i, j] if M[i, j] else 1
        st.session_state.custom_A = pd.DataFrame(M, index=CRITERIA, columns=CRITERIA)
    else:
        mt = A.copy()
        mt = mt.map(frac)
        mt.insert(0, "Kriteria", [f"{k} {CRIT_NAMES[k]}" for k in mt.index])
        table(mt.reset_index(drop=True))
    show(f'<p class="small">λ maks {num(res_ahp["lambda_max"], 3)}, CI {num(res_ahp["CI"], 4)}, '
         f'CR {num(res_ahp["CR"], 4)}.</p>')

    show('<h3 class="sec">Bobot ketiga strategi</h3>')
    comp = pd.DataFrame({s: ahp(strategy_matrix(s))["weights"] for s in STRATEGIES})
    long = comp.reset_index(names="k").melt("k", var_name="Strategi", value_name="Bobot")
    long["Kriteria"] = long["k"].map(lambda k: f"{k} {CRIT_NAMES[k]}")
    long["Label"] = long["Bobot"].map(lambda v: num(v * 100, 1) + "%")
    others = [s for s in STRATEGIES if s != strategy]
    order = ([strategy] if strategy in STRATEGIES else []) + others
    shades = ["#7C3AED", "#B9A6E8", "#E0D7F4"] if strategy in STRATEGIES else ["#9F7AEA", "#B9A6E8", "#E0D7F4"]
    base = alt.Chart(long).encode(
        y=alt.Y("Kriteria:N", title=None, sort=[f"{k} {CRIT_NAMES[k]}" for k in CRITERIA],
                axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
        yOffset=alt.YOffset("Strategi:N", sort=order),
        x=alt.X("Bobot:Q", title="Bobot", axis=alt.Axis(format="%", grid=True, tickCount=5)),
        color=alt.Color("Strategi:N", sort=order, scale=alt.Scale(domain=order, range=shades)),
        tooltip=["Strategi", "Kriteria", alt.Tooltip("Bobot:Q", format=".1%")])
    bars = base.mark_bar(height=9, cornerRadiusEnd=2)
    labels = base.mark_text(align="left", dx=4, fontSize=11).encode(text="Label:N", color=alt.value(MUTED))
    st.altair_chart(chart_style((bars + labels).properties(height=430)), theme=None)
    show('<p class="small">Pada strategi pengurangan stok, tren penjualan (C5) diperlakukan sebagai cost: '
         'produk yang penjualannya menurun lebih mendesak dihabiskan stoknya.</p>')

# ------------------------------------------------------------------ 3. Skenario
if page == "Skenario":
    show('<p class="lead">Bandingkan hasil ketiga strategi pada beberapa tingkat diskon. Jumlah slot, '
         'asumsi margin, dan syarat produk mengikuti panel kiri.</p>')
    disc_list = st.multiselect("Diskon yang dibandingkan (%)", [10, 15, 20, 25, 30, 40, 50],
                               default=[10, 20, 30])
    rows = []
    for s in STRATEGIES:
        for d in disc_list:
            r = run_decision(tab, ahp(strategy_matrix(s))["weights"], CRIT_TYPE[s], slots,
                             d / 100, margin_shift, drop_neg)["summary"]
            rows.append({"Strategi": s, "Diskon": f"{d}%", "Produk": r["n_selected"],
                         "Selisih unit": r["units_sale"] - r["units_base"],
                         "Selisih omzet": r["rev_sale"] - r["rev_base"],
                         "Selisih laba": r["profit_sale"] - r["profit_base"],
                         "Stok terjual": 100 * (r["stock_cleared_sale"] if r["n_selected"] else 0)})
    if rows:
        sc = pd.DataFrame(rows)
        signed = lambda f: (lambda v: f'<span class="{cls(v)}">{f(v)}</span>')
        table(sc, fmt={"Produk": str,
                       "Selisih unit": signed(lambda v: ("+" if v > 0 else "") + num(v)),
                       "Selisih omzet": signed(lambda v: gbp(v, sign=True)),
                       "Selisih laba": signed(lambda v: gbp(v, sign=True)),
                       "Stok terjual": lambda v: num(v, 1) + "%"})
        show('<p class="small">Stok terjual = porsi stok produk terpilih yang diperkirakan habis dalam '
             'minggu flash sale.</p>')
    else:
        show('<p class="small">Pilih minimal satu tingkat diskon untuk dibandingkan.</p>')

    rg = impact_range(tab, sel.index, discount, margin_shift)
    if not rg.empty:
        show(f'<h3 class="sec">Rentang dampak bila ramalan meleset</h3>')
        show(f'<p class="small">Daftar produk strategi {strategy.lower()} dan diskon {int(discount*100)}% '
             'dari panel kiri tetap; hanya permintaan yang diganti ke batas bawah (pesimis) atau batas atas '
             '(optimis) rentang ramalan. Stok dan harga tidak berubah.</p>')
        signed = lambda f: (lambda v: f'<span class="{cls(v)}">{f(v)}</span>')
        rg.columns = ["Skenario", "Selisih unit", "Selisih omzet", "Selisih laba"]
        table(rg, fmt={"Selisih unit": signed(lambda v: ("+" if v > 0 else "") + num(v)),
                       "Selisih omzet": signed(lambda v: gbp(v, sign=True)),
                       "Selisih laba": signed(lambda v: gbp(v, sign=True))})

# ------------------------------------------------------------------ 4. Sensitivitas
if page == "Sensitivitas":
    show(f'<p class="lead">Bobot satu kriteria diubah, lalu bobot lainnya disesuaikan agar totalnya tetap 1. '
         f'Angka di tabel adalah jumlah produk yang keluar dari {slots} teratas. Makin gelap, makin sensitif.</p>')
    oat = sensitivity_oat(tab, weights, types, slots)
    piv = oat.pivot(index="kriteria", columns="perubahan", values="produk_keluar_topN")
    piv.columns = [f"{int(c*100):+d}%".replace("-", "−") for c in piv.columns]
    piv.insert(0, "Kriteria", [f"{k} {CRIT_NAMES[k]}" for k in piv.index])
    piv.insert(1, "Bobot", [num(weights[k], 3) for k in piv.index])
    hm = max(int(piv.iloc[:, 2:].values.max()), 5)   # skala tetap: 5 produk berganti = paling gelap
    table(piv.reset_index(drop=True), heat=list(piv.columns[2:]), heat_max=hm,
          fmt={c: (lambda v: str(int(v))) for c in piv.columns[2:]})
    rho = oat["spearman_rank"].min()
    show(f'<p class="small">Korelasi peringkat terendah terhadap peringkat awal: {num(rho, 3)}. '
         'Menaikkan semua bobot bersamaan tidak diuji karena setelah dinormalisasi bobotnya kembali sama '
         'dan hasilnya pasti identik.</p>')

    show('<h3 class="sec">Titik kritis</h3>')
    show('<p class="small">Perubahan bobot terkecil yang sudah mengganti minimal satu produk di daftar. '
         'Perhitungannya agak lama karena mencoba setiap langkah 1%.</p>')
    if st.button("Hitung titik kritis"):
        cc = critical_change(tab, weights, types, slots)
        out = pd.DataFrame({
            "Kriteria": cc["kriteria"] + " " + cc["nama"],
            "Bobot": cc["bobot"].map(lambda v: num(v, 3)),
            "Naik (relatif)": cc["kritis_naik_%"].map(lambda v: "tidak berubah" if pd.isna(v) else f"+{v:.0f}%"),
            "Naik (absolut)": cc["kritis_naik_abs"].map(lambda v: "–" if pd.isna(v) else "+" + num(v, 3)),
            "Turun (relatif)": cc["kritis_turun_%"].map(lambda v: "tidak berubah" if pd.isna(v) else f"−{v:.0f}%"),
            "Turun (absolut)": cc["kritis_turun_abs"].map(lambda v: "–" if pd.isna(v) else "−" + num(v, 3)),
        })
        table(out)

# ------------------------------------------------------------------ 5. Peramalan
if page == "Peramalan":
    best = ms["best_model"]
    new_fmt = "WAPE_val_%" in ev.columns
    row_best = ev[ev["model"] == best].iloc[0] if (ev["model"] == best).any() else ev.iloc[-1]
    is_base = ev["model"].str.contains("MA4|Moving", regex=True)
    row_ma = ev[is_base].iloc[0]
    better = row_best["WAPE_%"] < row_ma["WAPE_%"]
    t0, t1 = pd.Timestamp(ms["test_weeks"][0]), pd.Timestamp(ms["test_weeks"][1])
    show(f'<p class="lead">Metode terpilih untuk C1: <b>{html.escape(best)}</b>. '
         f'Pada 12 minggu uji ({t0.day} {BULAN[t0.month-1]} – {t1.day} {BULAN[t1.month-1]} {t1.year}) '
         f'ramalannya meleset rata-rata <b>{num(row_best["WAPE_%"], 1)}%</b> dari penjualan aktual, '
         f'{"lebih baik" if better else "lebih buruk"} daripada moving average 4 minggu ({num(row_ma["WAPE_%"], 1)}%), '
         f'dan lebih akurat pada {ms["lgbm_better_products"]} dari {len(tab)} produk.</p>')

    if new_fmt:
        show(f'<p class="small">Semua metode diuji walk-forward: tiap minggu model dilatih ulang dengan data '
             f'sebelum minggu itu. Aturan pemilihan ditetapkan sebelum melihat data uji: '
             f'{html.escape(ms.get("selection_rule", ""))}. Bias = selisih total ramalan terhadap total aktual.</p>')
        tb = ev.sort_values("WAPE_val_%").copy()
        tb["Metode"] = tb.apply(lambda r: ("● " if r["terpilih"] else "") + r["model"]
                                + ("" if r["lolos_bias"] else " (bias > batas)"), axis=1)
        out = tb[["Metode", "WAPE_val_%", "bias_val_%", "WAPE_%", "bias_%", "MAE", "menang_vs_MA4"]]
        out.columns = ["Metode", "WAPE validasi", "Bias validasi", "WAPE uji", "Bias uji",
                       "MAE uji (unit)", "Produk menang vs MA4"]
        pct = lambda v: num(v, 1) + "%"
        spct = lambda v: ("+" if v > 0 else "") + num(v, 1) + "%"
        table(out.reset_index(drop=True), fmt={"WAPE validasi": pct, "Bias validasi": spct, "WAPE uji": pct,
                                               "Bias uji": spct, "MAE uji (unit)": lambda v: num(v, 1),
                                               "Produk menang vs MA4": lambda v: str(int(v))})
        if ms.get("significance"):
            sg = pd.DataFrame(ms["significance"])
            sg.columns = ["Pembanding", "Statistik DM (HLN)", "p Diebold-Mariano", "p Wilcoxon per produk"]
            show('<h3 class="sec">Uji signifikansi</h3>')
            show(f'<p class="small">H1: {html.escape(best)} lebih akurat daripada pembanding '
                 '(satu sisi, α 0,05).</p>')
            table(sg, fmt={c: (lambda v: num(v, 4)) for c in sg.columns[1:]})
        if "interval_quantiles" in ms:
            ql, qh = ms["interval_quantiles"]
            show(f'<p class="small">Rentang ketidakpastian C1 memakai LightGBM kuantil {num(ql*100, 1)}%–'
                 f'{num(qh*100, 1)}% (lebar dipilih di validasi, cakupan {num(ms["interval_coverage_val"], 1)}%; '
                 f'di 12 minggu uji {num(ms["interval_coverage_test"], 1)}%, target 80%).</p>')
    else:
        table(pd.DataFrame({"Model": ev["model"], "MAE (unit/minggu)": ev["MAE"], "WAPE": ev["WAPE_%"]}),
              fmt={"MAE (unit/minggu)": lambda v: num(v, 1), "WAPE": lambda v: num(v, 1) + "%"})

    code = st.selectbox("Produk", tab.index,
                        format_func=lambda k: f"{tab.loc[k, 'Description'].title()} ({k})")
    cols = {"qty": "Aktual", "pred_lgbm": "Metode terpilih", "pred_ma4": "Moving average 4 minggu"}
    if "pred_lama" in ft.columns:
        cols["pred_lama"] = "LightGBM versi lama"
    d = ft[ft["StockCode"] == code][["week"] + list(cols)].rename(columns=cols)
    long = d.melt("week", var_name="Seri", value_name="Unit")
    order = list(cols.values())
    colors = [INK, DATA, "#A49CBC", "#D9D2EA"][:len(order)]
    dashes = [[1, 0], [1, 0], [5, 4], [2, 3]][:len(order)]
    line = alt.Chart(long).mark_line(strokeWidth=2.2, point=alt.OverlayMarkDef(size=36, filled=True)).encode(
        x=alt.X("week:T", title=None, axis=alt.Axis(grid=False, tickCount=6, labelExpr=(
            "date(datum.value) + ' ' + ['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des']"
            "[month(datum.value)]"))),
        y=alt.Y("Unit:Q", title="Unit per minggu",
                axis=alt.Axis(labelExpr="replace(format(datum.value, ',.0f'), ',', '.')")),
        color=alt.Color("Seri:N", sort=order, scale=alt.Scale(domain=order, range=colors)),
        strokeDash=alt.StrokeDash("Seri:N", sort=order, scale=alt.Scale(domain=order, range=dashes)),
        tooltip=[alt.Tooltip("week:T", title="Minggu", format="%d %b %Y"), "Seri", alt.Tooltip("Unit:Q", format=",.0f")])
    st.altair_chart(chart_style(line.properties(height=340)), theme=None)
    if "forecast_lo" in tab:
        r = tab.loc[code]
        show(f'<p class="small">Ramalan minggu depan: <b>{num(r["forecast"])}</b> unit '
             f'(rentang {num(r["forecast_lo"])}–{num(r["forecast_hi"])} unit).</p>')

# ------------------------------------------------------------------ 6. Data
if page == "Data":
    show('<p class="lead">Nilai keenam kriteria untuk setiap produk alternatif. Kolom bertanda bintang '
         'memakai data simulasi.</p>')
    nice = tab.rename(columns={
        "Description": "Produk", "price": "Harga", "unit_cost": "Biaya pokok*", "margin_rate": "Margin*",
        "stock": "Stok*", "forecast": "C1 Prediksi", "forecast_lo": "C1 batas bawah",
        "forecast_hi": "C1 batas atas", "elasticity": "Elastisitas",
        "elasticity_abs": "C2 |ε|", "margin_unit": "C3 Margin/unit", "weeks_cover": "C4 Minggu stok",
        "trend": "C5 Tren %/mgg", "return_rate": "C6 Retur"}).rename_axis("Kode")
    nice["Produk"] = nice["Produk"].map(lambda d: html.unescape(nice_name(d)))
    st.dataframe(nice.round(3))
    show('<h3 class="sec">Korelasi antarkriteria</h3>')
    corr = tab[["forecast", "elasticity_abs", "margin_unit", "weeks_cover", "trend", "return_rate"]].corr("spearman")
    corr.index = corr.columns = CRITERIA
    corr.insert(0, "", CRITERIA)
    table(corr.reset_index(drop=True), fmt={c: (lambda v: num(v, 2)) for c in CRITERIA})
    off = corr[CRITERIA].abs().where(~np.eye(6, dtype=bool)).max().max()
    show(f'<p class="small">Korelasi Spearman. Pasangan terkuat hanya {num(off, 2)}, jadi kriteria tidak '
         'saling mengulang informasi.</p>' if off < 0.5 else
         f'<p class="small">Korelasi Spearman. Ada pasangan dengan korelasi {num(off, 2)}; pertimbangkan '
         'apakah kedua kriteria itu mengulang informasi.</p>')
