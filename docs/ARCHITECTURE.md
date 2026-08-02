# Arsitektur & Keputusan Desain — SIAGA-SBY

## Diagram alur data

```
[Sensor BMKG/Dinas SDA]   [Laporan warga]   [Teks medsos]
        │                       │                │
        └────────────┬──────────┴────────────────┘
                      ▼
           Pra-pemrosesan & sinkronisasi
           (waktu, lokasi, normalisasi teks)
                      ▼
   ┌──────────────────┴───────────────────┐
   ▼                                       ▼
Cabang Sensor                       Cabang Teks
RandomForest / XGBoost         TF-IDF + Logistic Regression
(risiko 3 kelas)                (relevansi, kredibilitas)
   │                                       │
   └──────────────┬────────────────────────┘
                   ▼
         Fusion Layer (MLP kecil)
                   ▼
     ┌─────────────┴──────────────┐
     ▼                             ▼
SHAP Explainability          Skor risiko akhir
(kontribusi fitur)                 │
     └─────────────┬───────────────┘
                    ▼
         API (FastAPI) — /api/*
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
  Dashboard BPBD           Aplikasi warga
  (web, operator)          (mobile, warga)
```

## Keputusan desain visual (frontend)

Ditulis mengikuti prinsip: warna & tipografi diturunkan dari subjek (sistem kebencanaan berbasis air), bukan template generik.

- **Palet:** biru sungai institusional (`#0E5C6B`) sebagai warna utama alih-alih biru korporat generik, dipasangkan dasar krem peta topografi (`#F3F1EA`) dan tiga warna risiko (hijau/kuning/merah tanah, bukan warna saturasi penuh) agar tidak terasa seperti alarm UI generik.
- **Tipografi:** Space Grotesk (judul, geometris — kesan teknis/instrumen), Inter (isi), IBM Plex Mono (angka sensor & timestamp — menegaskan ini adalah instrumen pembacaan data, bukan aplikasi media sosial).
- **Elemen signature:** cincin (ring) tinggi-muka-air pada Beranda aplikasi warga — mengikat visual ke inti sistem (sensor tinggi muka air) dan diulang secara konsisten sebagai penanda identitas, dan direplikasi sebagai radius lingkaran risiko pada peta dashboard.
- **Dashboard vs mobile:** dashboard memakai tata letak command-center (sidebar + grid panel) untuk konteks operator yang memantau banyak variabel sekaligus; aplikasi warga memakai phone-frame dengan satu fokus per layar (banner risiko, notifikasi, formulir lapor) sesuai prinsip *satu tugas per layar* untuk pengguna umum saat kondisi darurat.

## Keputusan teknis penting

1. **Model sensor:** RandomForest dan XGBoost dilatih dan dibandingkan otomatis (`train_sensor_branch`), yang terbaik (F1-macro) dipilih dan disimpan — bukan asumsi sepihak salah satu lebih baik.
2. **Explainability sebagai API, bukan post-hoc dashboard-only:** endpoint `/api/risk/explain` mengembalikan kontribusi SHAP terstruktur (bukan gambar statis) sehingga dapat dikonsumsi baik oleh dashboard maupun (di masa depan) notifikasi mobile — sejalan dengan klaim proposal "explainability sebagai fitur inti, bukan tambahan".
3. **In-memory store untuk laporan:** cukup untuk purwarupa demo; untuk produksi ganti dengan PostgreSQL + PostGIS (lokasi geografis) dan antrean pesan (mis. Redis/Kafka) untuk skala kota penuh.
4. **CORS terbuka (`*`)** khusus untuk kemudahan demo lokal; pada deployment, batasi ke origin resmi dashboard/aplikasi.
