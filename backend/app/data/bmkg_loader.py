"""
Loader untuk data curah hujan harian resmi BMKG (Stasiun Meteorologi Maritim
Tanjung Perak, Surabaya, ID WMO 96937) tahun 2025 — menggantikan generator
sintetis pada versi purwarupa sebelumnya.

File sumber: app/data/real_data/laporan_iklim_harian-*.xlsx (12 file, satu
per bulan, diunduh dari BMKG Data Online).
"""
from pathlib import Path

import numpy as np
import pandas as pd

REAL_DATA_DIR = Path(__file__).parent / "real_data"


def load_bmkg_daily_rainfall() -> pd.Series:
    """Gabungkan 12 file bulanan BMKG menjadi satu deret harian (365 hari,
    tahun 2025), diindeks 0..364 (hari_ke). Nilai hilang/error BMKG ('-',
    kosong) diisi 0 (tidak ada presipitasi tercatat)."""
    files = sorted(REAL_DATA_DIR.glob("laporan_iklim_harian-*.xlsx"))
    if not files:
        raise FileNotFoundError(f"Tidak ada file BMKG di {REAL_DATA_DIR}")

    frames = []
    for f in files:
        df = pd.read_excel(f, header=None)
        # baris data dimulai setelah header "TANGGAL","RR" (baris index 7)
        data_rows = df.iloc[8:].dropna(subset=[0])
        data_rows = data_rows[data_rows[0].astype(str).str.match(r"\d{2}-\d{2}-\d{4}")]
        dates = pd.to_datetime(data_rows[0], format="%d-%m-%Y")
        rr = pd.to_numeric(data_rows[1], errors="coerce")
        # Kode sentinel BMKG: 8888 = data tidak terukur, 9999 = data tidak ada.
        # Keduanya BUKAN nilai curah hujan sebenarnya dan harus di-null-kan,
        # bukan dianggap 0 (tidak hujan) atau dipakai apa adanya (akan
        # merusak skala data secara drastis).
        rr = rr.mask(rr.isin([8888, 9999]))
        frames.append(pd.DataFrame({"tanggal": dates, "curah_hujan_mm": rr.values}))

    full = pd.concat(frames).drop_duplicates(subset="tanggal").sort_values("tanggal")
    full = full.reset_index(drop=True)
    n_missing = full["curah_hujan_mm"].isna().sum()
    # Interpolasi linear untuk hari dengan data tidak terukur; sisa NaN di
    # ujung deret (jika ada) diisi 0.
    full["curah_hujan_mm"] = full["curah_hujan_mm"].interpolate(limit_direction="both").fillna(0.0)
    if n_missing:
        print(f"[bmkg_loader] {n_missing} hari dengan kode sentinel BMKG (8888/9999) "
              f"diinterpolasi dari hari-hari sekitarnya.")
    full["hari_ke"] = range(len(full))
    return full.set_index("hari_ke")["curah_hujan_mm"]


if __name__ == "__main__":
    series = load_bmkg_daily_rainfall()
    print(f"Total hari: {len(series)}")
    print(f"Curah hujan rata-rata: {series.mean():.1f} mm/hari")
    print(f"Curah hujan maksimum: {series.max():.1f} mm (hari ke-{series.idxmax()})")
    print(series.head())
