"""
Tahap 1 - Persiapan data (Subsistem Data). Mengikuti notebook SPK_Model.ipynb.

Input : data/raw/online_retail_II.xlsx (berkas asli UCI, 2 sheet)
        atau data/raw/online_retail_II.csv + data/raw/online_retail_II2.csv
Output: data/weekly_sales.csv   panel mingguan 100 produk alternatif (qty diredam + qty asli,
                                harga median, jumlah invoice & pelanggan per minggu)
        data/products.csv       daftar alternatif + deskripsi + tingkat retur
        data/clean_summary.json ringkasan pembersihan (untuk laporan)

Jalankan: python prepare_data.py
"""
import json
import os

import numpy as np
import pandas as pd

XLSX = "data/raw/online_retail_II.xlsx"
RAW_CSV = ["data/raw/online_retail_II.csv", "data/raw/online_retail_II2.csv"]

N_ALTERNATIF = 100        # Top 100 produk terlaris
MIN_WEEK_SHARE = 0.80     # terjual di >= 80% minggu
ACTIVE_WEEKS = 8          # masih terjual dalam 8 minggu terakhir
TEST_WEEKS = 12           # periode uji (dipakai juga untuk batas redam pencilan agar tidak bocor)
NON_PRODUCTS = ["POST", "DOT", "M", "BANK CHARGES", "AMAZONFEE", "D", "CRUK", "C2",
                "ADJUST", "ADJUST2", "S"]


UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def download_raw():
    """Unduh dataset dari UCI bila belum ada (sama seperti notebook)."""
    import urllib.request
    import zipfile
    os.makedirs("data/raw", exist_ok=True)
    zpath = "data/raw/online_retail_ii.zip"
    print("Dataset belum ada, mengunduh dari UCI (+-45 MB)...")
    urllib.request.urlretrieve(UCI_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall("data/raw")
    os.remove(zpath)


def load_raw():
    if not os.path.exists(XLSX) and not all(os.path.exists(p) for p in RAW_CSV):
        try:
            download_raw()
        except Exception as e:
            raise SystemExit(
                f"Dataset tidak ditemukan dan gagal diunduh ({e}).\n"
                f"Unduh manual dari {UCI_URL}, ekstrak, lalu simpan sebagai {os.path.abspath(XLSX)}\n"
                f"Pastikan perintah dijalankan dari dalam folder PROJECT-SPK "
                f"(folder sekarang: {os.getcwd()}).")
    if os.path.exists(XLSX):
        sheets = pd.read_excel(XLSX, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        parts = [pd.read_csv(p, encoding="utf-8-sig", dtype={"Invoice": str, "StockCode": str})
                 for p in RAW_CSV]
        df = pd.concat(parts, ignore_index=True)
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], dayfirst=True)
    return df


def upper_bound(s):
    """Batas atas redam pencilan: median + 5 x MAD dari minggu yang terjual (std bila MAD = 0)."""
    pos = s[s > 0]
    if len(pos) == 0:
        return np.inf
    med = np.median(pos)
    mad = np.median(np.abs(pos - med))
    return med + 5 * (mad if mad > 0 else np.std(pos))


def main():
    s = {}
    df = load_raw()
    s["baris_mentah"] = len(df)

    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"]).dt.tz_localize(None)

    # 1. duplikat persis (termasuk tumpang tindih 1-9 Des 2010 bila memakai 2 berkas CSV)
    n0 = len(df)
    df = df.drop_duplicates().copy()
    s["duplikat_dibuang"] = n0 - len(df)

    # 2. kode non-produk
    n0 = len(df)
    df = df[~df["StockCode"].isin(NON_PRODUCTS)]
    df = df[~df["StockCode"].str.startswith(("TEST", "gift_"))]
    s["baris_non_produk_dibuang"] = n0 - len(df)

    # 3. pembatalan (untuk C6) dan penjualan valid
    is_cancel = df["Invoice"].str.startswith("C")
    cancels = df[is_cancel & (df["Quantity"] < 0)].copy()
    cancels["CancelQty"] = cancels["Quantity"].abs()
    sales = df[(~is_cancel) & (df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    s["baris_penjualan_valid"] = len(sales)
    s["baris_pembatalan"] = len(cancels)
    desc_map = sales.dropna(subset=["Description"]).groupby("StockCode")["Description"].last()

    # minggu dimulai Senin; buang minggu terakhir yang belum lengkap
    d = sales["InvoiceDate"]
    sales["week"] = d.dt.normalize() - pd.to_timedelta(d.dt.dayofweek, unit="D")
    last_day = sales["InvoiceDate"].max().normalize()
    max_week = sales.loc[sales["week"] + pd.Timedelta(days=6) <= last_day, "week"].max()
    sales = sales[sales["week"] <= max_week].copy()
    test_start = max_week - pd.Timedelta(weeks=TEST_WEEKS - 1)

    # C6: tingkat retur = unit dibatalkan / unit terjual
    sold = sales.groupby("StockCode")["Quantity"].sum()
    canceled = cancels.groupby("StockCode")["CancelQty"].sum()
    return_rate = (canceled / sold).fillna(0).clip(0, 1)

    weeks = pd.date_range(sales["week"].min(), max_week, freq="W-MON")
    s["periode_minggu"] = [str(weeks[0].date()), str(max_week.date())]
    s["jumlah_minggu"] = len(weeks)

    # ---------- pemilihan alternatif ----------
    weeks_active = sales.groupby("StockCode")["week"].nunique()
    rutin = weeks_active[weeks_active >= MIN_WEEK_SHARE * len(weeks)].index
    recent_start = max_week - pd.Timedelta(weeks=ACTIVE_WEEKS - 1)
    active = sales.loc[sales["week"] >= recent_start, "StockCode"].unique()
    eligible = rutin.intersection(active)
    chosen = (sales[sales["StockCode"].isin(eligible)].groupby("StockCode")["Quantity"].sum()
              .nlargest(N_ALTERNATIF).index.tolist())
    s["produk_total"] = int(sales["StockCode"].nunique())
    s["produk_rutin_80pct"] = len(rutin)
    s["produk_rutin_dan_aktif"] = len(eligible)
    s["alternatif_dipilih"] = len(chosen)

    sub = sales[sales["StockCode"].isin(chosen)].copy()

    # harga anomali (> 3x atau < 1/3x median produk): unit tetap dihitung, harganya diabaikan
    ratio = sub["Price"] / sub.groupby("StockCode")["Price"].transform("median")
    sub["PriceOK"] = ratio.between(1 / 3, 3)
    s["baris_harga_anomali"] = int((~sub["PriceOK"]).sum())

    g = sub.groupby(["StockCode", "week"])
    agg = pd.DataFrame({
        "qty": g["Quantity"].sum(),
        "n_orders": g["Invoice"].nunique(),
        "n_cust": g["Customer ID"].nunique(),
    })
    agg["price"] = sub[sub["PriceOK"]].groupby(["StockCode", "week"])["Price"].median()
    idx = pd.MultiIndex.from_product([chosen, weeks], names=["StockCode", "week"])
    weekly = agg.reindex(idx).reset_index()
    weekly[["qty", "n_orders", "n_cust"]] = weekly[["qty", "n_orders", "n_cust"]].fillna(0)
    weekly["price"] = weekly.groupby("StockCode")["price"].transform(lambda x: x.ffill().bfill())

    # redam pesanan raksasa; batas dihitung HANYA dari minggu sebelum periode uji
    bounds = weekly[weekly["week"] < test_start].groupby("StockCode")["qty"].apply(upper_bound)
    ub = weekly["StockCode"].map(bounds)
    weekly["qty_raw"] = weekly["qty"]
    s["minggu_produk_diredam"] = int((weekly["qty"] > ub).sum())
    weekly["qty"] = np.minimum(weekly["qty"], ub)
    weekly = weekly[["StockCode", "week", "qty", "qty_raw", "price", "n_orders", "n_cust"]]
    weekly.to_csv("data/weekly_sales.csv", index=False)

    prod = pd.DataFrame({"StockCode": chosen})
    prod["Description"] = prod["StockCode"].map(desc_map)
    prod["qty_total"] = prod["StockCode"].map(sold)
    prod["qty_returned"] = prod["StockCode"].map(canceled).fillna(0)
    prod["return_rate"] = prod["StockCode"].map(return_rate).round(4)
    prod.to_csv("data/products.csv", index=False)

    with open("data/clean_summary.json", "w") as f:
        json.dump(s, f, indent=2, default=str)
    print(json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()
