# SPK Pemilihan Produk Flash Sale (LightGBM + AHP-TOPSIS)

Sistem pendukung keputusan untuk memilih produk yang masuk slot flash sale minggu depan.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Folder `data/` sudah berisi hasil olahan, jadi aplikasi bisa langsung dijalankan.

Untuk menghitung ulang dari data mentah:

1. Unduh Online Retail II dari UCI (https://archive.ics.uci.edu/dataset/502/online+retail+ii)
   dan simpan sebagai `data/raw/online_retail_II.xlsx`
   (atau dua berkas CSV `online_retail_II.csv` dan `online_retail_II2.csv`).
2. `python prepare_data.py`  -> pembersihan, panel mingguan, Top 100 alternatif
3. `python build_model.py`   -> 9 kandidat peramalan (walk-forward), C1 + rentang, C2-C6 (+-4 menit)
   - `python build_model.py --tune` menambah kandidat Tweedie hasil Optuna (perlu `pip install optuna`)
4. `python report_results.py` -> tabel hasil untuk laporan (folder `results/`)

## Struktur

| Berkas | Isi |
| --- | --- |
| `prepare_data.py` | Subsistem data: pembersihan & agregasi |
| `build_model.py` | Peramalan walk-forward 9 kandidat, pemilihan di validasi (WAPE terendah, \|bias\| <= 10%), interval kuantil, C1-C6 |
| `dss_core.py` | AHP 3 strategi, TOPSIS, estimasi dampak, sensitivitas OAT & titik kritis |
| `app.py` | Subsistem dialog (Streamlit) |
| `data/assumptions.csv` | Stok & margin **SIMULASI** (dataset tidak memuat keduanya) |

Logika model mengikuti notebook `SPK_Model.ipynb` (Top 100 produk rutin & masih aktif, redam
pencilan tanpa kebocoran data uji, LightGBM Tweedie + fitur pesanan, elastisitas efek tetap + shrinkage,
C5 digeser +20 sebelum normalisasi TOPSIS).

## Mengganti data simulasi

Siapkan CSV berkolom `StockCode, margin_rate, stock` (margin_rate 0-1),
lalu unggah lewat sidebar aplikasi (Lanjutan -> Data stok dan biaya).

Geser asumsi margin tidak lagi dibatasi +-15 poin: rentangnya dihitung dari data, yaitu sampai
semua produk mentok di batas margin 1% (bawah) atau 95% (atas). Untuk data simulasi: -54 s.d. +75.

## Mengubah penilaian AHP

Matriks perbandingan berpasangan ada di `dss_core.py` (`_UPPER`), atau isi langsung
lewat strategi "Kustom" di tab Bobot AHP.

## Tampilan

- `app.py` tampilan baru; `app_lama.py` tampilan lama (logika sama, di `dss_core.py`).
- Tema warna di `.streamlit/config.toml`.
- Huruf Archivo disertakan di `static/` (lisensi OFL, lihat `static/Archivo-OFL.txt`) sehingga
  tampilan tetap sama tanpa koneksi internet.
