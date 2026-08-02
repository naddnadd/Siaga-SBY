# SIAGA-SBY
**Sistem Cerdas Peringatan Dini dan Intelijen Bencana Multimodal yang Ringan dan Transparan (Explainable) untuk Ketahanan Kota Surabaya**
GEMASTIK XIX 2026 — Divisi VI Kota Cerdas

Purwarupa berjalan (working prototype) dari proposal: backend ML + API, dashboard pemerintah, dan aplikasi warga — mengimplementasikan seluruh empat lapisan arsitektur pada Bab 4 proposal.

## Isi paket

```
siaga-sby/
├── backend/
│   ├── app/
│   │   ├── data/data_gen.py       # generator data sintetis (sensor + teks)
│   │   ├── ml/train_models.py     # pipeline pelatihan 3 cabang model + SHAP
│   │   ├── models/                # model terlatih, metrik, shap_summary.png
│   │   └── main.py                # FastAPI — lapisan internet of services
│   └── requirements.txt
├── frontend/
│   ├── dashboard.html             # dashboard BPBD/Diskominfo (peta, SHAP, tren, verifikasi)
│   ├── mobile.html                # aplikasi warga (Beranda, Notifikasi, Lapor Kejadian)
│   ├── tokens.css                 # sistem desain bersama
│   └── config.js                  # alamat API backend
└── docs/ARCHITECTURE.md           # rincian arsitektur & keputusan desain
```

## Menjalankan

```bash
cd backend
pip install -r requirements.txt
python -m app.ml.train_models          # ~30 detik, hasilkan model + data sintetis
uvicorn app.main:app --reload --port 8000
```

Lalu di terminal lain:
```bash
cd frontend
python -m http.server 8080
```
Buka `http://localhost:8080/dashboard.html` (panel BPBD) dan `http://localhost:8080/mobile.html` (aplikasi warga, tampilan phone-frame). Keduanya memanggil API yang sama secara real-time (polling 20 detik) sehingga laporan yang dikirim dari mobile langsung muncul di antrean verifikasi dashboard.

## Pemetaan ke arsitektur proposal (Bab 4.1)

| Lapisan proposal | Implementasi di kode |
|---|---|
| Pengumpulan data (sensor, laporan warga, medsos, historis) | `data_gen.py` mensimulasikan curah hujan & TMA per jam untuk 3 kecamatan pilot, serta korpus teks berlabel gaya media sosial Indonesia |
| Pra-pemrosesan | Sinkronisasi waktu/lokasi pada agregasi harian (`/api/sensors/history`); TF-IDF menangani bahasa gaul & singkatan pada cabang teks |
| Fusi multimodal | `train_sensor_model` (RandomForest/XGBoost) + `train_text_branch` (relevansi & kredibilitas) digabung `train_fusion_layer` (MLP) |
| Explainability & peringatan | `shap.TreeExplainer` pada model sensor; endpoint `/api/risk/explain` mengembalikan kontribusi fitur + narasi otomatis, ditampilkan di panel SHAP dashboard |

## Hasil evaluasi (curah hujan BMKG nyata 2025 + teks sintetis, 1 kali jalan `train_models.py`)

| Cabang | Metrik | Nilai |
|---|---|---|
| Sensor (RandomForest, terpilih vs XGBoost, class-balanced) | Akurasi / F1-macro | ~0.94 / 0.83 |
| Teks — relevansi laporan | F1 | 1.000 |
| Teks — kredibilitas laporan | F1 | 1.000 |
| Fusion (MLP, oversampling seimbang) | Akurasi / F1-macro | 0.93 / 0.93 |

**Catatan jujur soal metrik:**
- F1 sempurna pada cabang teks adalah artefak dari korpus sintetis berbasis templat (kelas sangat mudah dipisahkan secara leksikal), bukan indikasi model siap produksi. Cantumkan sebagai kerja lanjutan: evaluasi pada data teks nyata sebelum klaim performa akhir.
- Skor sensor F1-macro (bukan lagi 0.87 seperti versi sintetis-murni) mencerminkan data curah hujan yang sekarang **nyata** dan jauh lebih timpang kelasnya (rendah jauh lebih sering daripada tinggi) — lihat bagian "Data nyata" di bawah. Ini justru lebih jujur/robust daripada versi sintetis sebelumnya yang terlalu mudah dipisahkan.

## Mengganti data sintetis dengan data nyata

- **Sensor:** ganti isi `backend/app/data/sensor_data.csv` (atau tulis fetcher baru) dengan skema kolom yang sama dari API BMKG / Dinas SDA, lalu jalankan ulang `train_models.py`.
- **Teks:** ganti `text_reports.csv` dengan data berlabel nyata (mis. anotasi manual laporan PetaBencana.id). Kontrak modul (`vectorizer.transform(text) -> clf.predict_proba`) sengaja dibuat generik agar `TfidfVectorizer + LogisticRegression` dapat diganti wrapper distilled-IndoBERT tanpa mengubah `main.py`.
- **Mengapa bukan IndoBERT penuh di purwarupa ini:** lingkungan pengembangan tidak memiliki akses ke bobot pra-latih (tanpa koneksi ke HuggingFace Hub), dan proposal sendiri menegaskan prinsip *lightweight AI* (Batasan Aplikasi, poin 6) — model distilasi/compact, bukan transformer skala server. TF-IDF + regresi logistik dipilih sebagai *stand-in* yang konsisten dengan prinsip itu sekaligus 100% reproducible tanpa dependensi eksternal.

## Data nyata yang sudah terintegrasi (update)

Sejak revisi ini, proyek menggunakan **dua sumber data nyata**, bukan lagi sepenuhnya sintetis:

**1. Curah hujan — BMKG (real, terintegrasi penuh ke pipeline)**
`app/data/real_data/laporan_iklim_harian-*.xlsx` — data harian resmi Stasiun Meteorologi Maritim Tanjung Perak (ID WMO 96937), tahun 2025 penuh (365 hari). Dimuat lewat `app/data/bmkg_loader.py`, yang secara otomatis membersihkan kode sentinel BMKG (`8888` = data tidak terukur, `9999` = data tidak ada) dengan interpolasi linear — tanpa pembersihan ini rata-rata curah hujan akan salah total (≈979 mm/hari, bukan ~6 mm/hari yang realistis).

Konsekuensi jujur dari memakai data nyata: curah hujan asli jauh lebih rendah dan jarang ekstrem dibanding generator sintetis sebelumnya, sehingga label risiko jadi sangat timpang (7.884 hari "rendah" vs 131 hari "tinggi" dari total ~8.760 baris). Model sensor memakai `class_weight="balanced_subsample"` (RandomForest) dan `sample_weight` (XGBoost), serta fusion layer memakai oversampling seimbang per kelas — tanpa ini F1-macro fusion jatuh ke ~0.16–0.58. Hasil akhir: sensor F1-macro 0.83, fusion F1-macro 0.93 (lihat `app/models/summary_metrics.json` untuk angka terkini).

Tinggi muka air (TMA) **masih sintetis**, diturunkan dari curah hujan asli + profil drainase per kecamatan — tidak ada data sensor TMA publik untuk tiga kecamatan pilot.

**2. Log kejadian bencana — OCR dari sistem BPBD Jatim (real, referensi/validasi)**
`app/data/real_data/jatim_disaster_log_full.csv` — ±5.500 baris kejadian bencana se-Jawa Timur, di-OCR dari `Log Kejadian2.pdf` (328 halaman, sistem `smartpb.bpbd.jatimprov.go.id`) memakai Tesseract + rekonstruksi kolom berbasis koordinat. **Bukan** hasil parsing sempurna — beberapa baris hilang (halaman dengan 1 baris di dekat batas header, ~6% halaman) dan kolom kadang tercampur karena teks berbungkus dalam sel tabel.

`app/data/real_data/surabaya_candidates.csv` — 60 baris kandidat "menyebut Surabaya", disaring dari kolom teks penuh. **Perlu diverifikasi manual**: mayoritas adalah penyebutan nama jalan lintas provinsi ("Jl. Raya Surabaya-Malang", "Surabaya-Madiun"), bukan kejadian yang benar-benar terjadi di Kota Surabaya — kolom `kab_kota` pada baris tersebut umumnya menunjukkan kabupaten lain (Pasuruan, Nganjuk, dst). Log ini belum dipakai untuk melatih model (hanya tersedia sebagai referensi/validasi silang); mengintegrasikannya sebagai label training memerlukan pembersihan lokasi lebih lanjut.

## Kerja lanjutan (untuk dicantumkan di laporan/presentasi lomba)

1. Integrasi resmi API BMKG realtime dan data Dinas SDA untuk TMA (mengganti model TMA sintetis).
2. Pembersihan lokasi pada `jatim_disaster_log_full.csv` (disambiguasi nama jalan vs kabupaten/kota) agar layak dipakai sebagai label training, bukan sekadar referensi.
3. Anotasi data teks nyata (mis. PetaBencana.id) + fine-tuning/distilasi IndoBERT sungguhan untuk cabang teks.
4. Autentikasi & role-based access untuk dashboard (petugas BPBD vs Diskominfo).
5. Notifikasi push nyata (FCM/APNs) menggantikan polling.
6. Uji beban inferensi di perangkat edge (mis. Raspberry Pi kecamatan) untuk memvalidasi klaim *lightweight*.

Lihat `docs/ARCHITECTURE.md` untuk detail desain sistem dan keputusan visual.
