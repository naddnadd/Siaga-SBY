"""
Generator data sintetis untuk SIAGA-SBY.

Karena API resmi BMKG / Dinas SDA Kota Surabaya memerlukan kredensial
kelembagaan yang belum tersedia pada tahap purwarupa, modul ini
menghasilkan data sintetis yang secara statistik meniru karakteristik
data curah hujan, tinggi muka air, dan laporan warga di tiga kecamatan
pilot (Gubeng, Wonokromo, Tegalsari). Struktur data (kolom, satuan,
rentang nilai) dirancang agar dapat diganti langsung dengan data resmi
saat kerja sama dengan BPBD/Dinas SDA terbentuk (lihat README bagian
"Mengganti data sintetis dengan data nyata").
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
KECAMATAN = ["Gubeng", "Wonokromo", "Tegalsari"]
OUT_DIR = Path(__file__).parent

# Karakteristik dasar tiap kecamatan (mempengaruhi kerentanan genangan)
PROFILE = {
    "Gubeng":    {"base_water_cm": 38, "drainage_factor": 0.85, "tide_sensitivity": 0.3},
    "Wonokromo": {"base_water_cm": 45, "drainage_factor": 1.10, "tide_sensitivity": 0.6},
    "Tegalsari": {"base_water_cm": 41, "drainage_factor": 0.95, "tide_sensitivity": 0.4},
}


def _risk_label(rainfall_3d, water_level, laporan_count, drainage_factor):
    """Aturan dasar (rule-based ground truth) untuk melabeli tingkat risiko
    genangan, dipakai sebagai target pelatihan model. Ambang nilai mengacu
    pada kombinasi curah hujan kumulatif 3 hari (mm) dan tinggi muka air (cm),
    dimoderasi oleh faktor drainase dan intensitas laporan warga."""
    score = (
        0.5 * (rainfall_3d / 150)
        + 0.35 * (water_level / 120)
        + 0.15 * min(laporan_count / 10, 1.0)
    ) * drainage_factor
    score += RNG.normal(0, 0.05)
    if score >= 0.62:
        return "tinggi", score
    elif score >= 0.38:
        return "sedang", score
    return "rendah", score


def generate_sensor_data(n_days=365, readings_per_day=8):
    """Data time-series curah hujan (REAL, BMKG Tanjung Perak 2025) &
    tinggi muka air (sintetis, diturunkan dari curah hujan nyata + profil
    drainase per kecamatan) per kecamatan.

    Curah hujan bersumber dari app/data/real_data (lihat bmkg_loader.py).
    Tinggi muka air tetap sintetis karena tidak ada data sensor TMA publik
    yang tersedia untuk tiga kecamatan pilot (lihat README bagian data)."""
    from app.data.bmkg_loader import load_bmkg_daily_rainfall
    bmkg = load_bmkg_daily_rainfall()
    n_days = min(n_days, len(bmkg))

    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")

    rows = []
    for kec in KECAMATAN:
        prof = PROFILE[kec]
        # Curah hujan sama untuk satu stasiun kota (Tanjung Perak mewakili
        # Surabaya secara umum); variasi antar-kecamatan datang dari profil
        # drainase & sensitivitas pasang, bukan dari curah hujan itu sendiri
        # (BMKG tidak menyediakan data per-kecamatan untuk purwarupa ini).
        rainfall_series = bmkg.values[:n_days]

        for d in range(n_days):
            r3d = rainfall_series[max(0, d - 2):d + 1].sum()
            for t in range(readings_per_day):
                hour = int(t * (24 / readings_per_day))
                tide = prof["tide_sensitivity"] * (1 + np.sin(2 * np.pi * hour / 24))
                water_level = (
                    prof["base_water_cm"]
                    + 0.55 * rainfall_series[d]
                    + 8 * tide
                    + RNG.normal(0, 3)
                )
                laporan_count = int(max(0, RNG.poisson(1 + water_level / 60)))
                label, score = _risk_label(r3d, water_level, laporan_count, prof["drainage_factor"])
                rows.append({
                    "tanggal": dates[d].strftime("%Y-%m-%d"),
                    "kecamatan": kec,
                    "hari_ke": d,
                    "jam": hour,
                    "curah_hujan_mm": round(float(rainfall_series[d]), 1),
                    "curah_hujan_3hari_mm": round(float(r3d), 1),
                    "tinggi_muka_air_cm": round(water_level, 1),
                    "laporan_warga_count": laporan_count,
                    "drainase_factor": prof["drainage_factor"],
                    "risk_score_truth": round(score, 4),
                    "risk_label": label,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sensor_data.csv", index=False)
    return df


# ---- Data teks laporan warga / media sosial (Bahasa Indonesia) ----
TEMPLATES_RELEVAN_KREDIBEL = [
    "Banjir di {loc} sudah setinggi {h} cm, warga mulai evakuasi ke tempat lebih tinggi.",
    "Update: genangan di depan {loc} makin naik sejak hujan deras tadi sore.",
    "Laporan dari lapangan, {loc} tergenang air kurang lebih {h} cm, akses jalan tersendat.",
    "Warga {loc} melaporkan air masuk ke rumah, ketinggian sekitar {h} cm.",
    "BPBD sudah turun ke {loc}, genangan {h} cm, arus lalu lintas dialihkan.",
    "Info terkini {loc}: hujan deras 2 jam terakhir, air mulai naik di beberapa gang.",
]
TEMPLATES_RELEVAN_TIDAK_KREDIBEL = [
    "KABAR BURUNG!! Katanya {loc} sudah tenggelam semua, buruan share!!!",
    "Denger2 bendungan deket {loc} jebol, padahal blm ada konfirmasi resmi ya guys",
    "Serem bgt katanya {loc} banjir sampe atap rumah, tp aku sendiri gak liat langsung",
    "Woy pada hoax jgn percaya, {loc} katanya kiamat air tapi gak ada fotonya sama sekali",
]
TEMPLATES_TIDAK_RELEVAN = [
    "Otw ke {loc} nih buat beli oleh-oleh, laper banget.",
    "Cuaca di {loc} enak buat nongkrong sore ini, ngopi dulu ah.",
    "Diskon gede-gedean nih toko baju daerah {loc}, buruan cus.",
    "Baru pindah rumah ke {loc}, salam kenal semuanya warga sekitar sini.",
    "Nonton konser deket {loc} kemarin seru banget, penontonnya rame.",
]


def generate_text_reports(n_per_class=250):
    """Data teks berlabel relevansi (bencana/bukan) dan kredibilitas
    (terverifikasi/berpotensi hoaks), meniru gaya bahasa gaul & singkatan
    media sosial Indonesia sesuai batasan pra-pemrosesan pada proposal."""
    rows = []

    def fill(t, loc):
        return t.format(loc=loc, h=RNG.integers(10, 90))

    for _ in range(n_per_class):
        loc = RNG.choice(KECAMATAN)
        rows.append({"teks": fill(RNG.choice(TEMPLATES_RELEVAN_KREDIBEL), loc),
                      "kecamatan": loc, "relevan": 1, "kredibel": 1})
        rows.append({"teks": fill(RNG.choice(TEMPLATES_RELEVAN_TIDAK_KREDIBEL), loc),
                      "kecamatan": loc, "relevan": 1, "kredibel": 0})
        rows.append({"teks": fill(RNG.choice(TEMPLATES_TIDAK_RELEVAN), loc),
                      "kecamatan": loc, "relevan": 0, "kredibel": 1})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(OUT_DIR / "text_reports.csv", index=False)
    return df


if __name__ == "__main__":
    sdf = generate_sensor_data()
    tdf = generate_text_reports()
    print(f"sensor_data.csv: {len(sdf)} baris")
    print(f"text_reports.csv: {len(tdf)} baris")
    print(sdf["risk_label"].value_counts())
