"""
SIAGA-SBY API — lapisan layanan (internet of services) yang menjembatani
model prediksi ke aplikasi warga (mobile) dan dashboard pemerintah (web).

Jalankan: uvicorn app.main:app --reload --port 8000
Dokumentasi interaktif otomatis: http://localhost:8000/docs
"""
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
MODELS_DIR = BASE / "models"
DATA_DIR = BASE / "data"
SENSOR_FEATURES = [
    "curah_hujan_mm", "curah_hujan_3hari_mm", "tinggi_muka_air_cm",
    "laporan_warga_count", "drainase_factor",
]
KECAMATAN_COORDS = {
    "Gubeng": {"lat": -7.2653, "lon": 112.7583},
    "Wonokromo": {"lat": -7.3122, "lon": 112.7367},
    "Tegalsari": {"lat": -7.2688, "lon": 112.7378},
}

app = FastAPI(title="SIAGA-SBY API", version="0.1.0",
              description="Sistem Cerdas Peringatan Dini dan Intelijen Bencana Multimodal Kota Surabaya")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------------------------------------------------------------- state ----
_models = {}
_sensor_df: Optional[pd.DataFrame] = None
_laporan_store: list[dict] = []


def _load_artifacts():
    required = ["sensor_model.joblib", "label_encoder.joblib", "shap_explainer.joblib",
                "text_vectorizer.joblib", "text_relevan_clf.joblib", "text_kredibel_clf.joblib"]
    missing = [f for f in required if not (MODELS_DIR / f).exists()]
    if missing:
        raise RuntimeError(
            f"Model belum dilatih, file hilang: {missing}. "
            "Jalankan: python -m app.ml.train_models"
        )
    _models["sensor_model"] = joblib.load(MODELS_DIR / "sensor_model.joblib")
    _models["label_encoder"] = joblib.load(MODELS_DIR / "label_encoder.joblib")
    _models["shap_explainer"] = joblib.load(MODELS_DIR / "shap_explainer.joblib")
    _models["text_vectorizer"] = joblib.load(MODELS_DIR / "text_vectorizer.joblib")
    _models["text_relevan_clf"] = joblib.load(MODELS_DIR / "text_relevan_clf.joblib")
    _models["text_kredibel_clf"] = joblib.load(MODELS_DIR / "text_kredibel_clf.joblib")


@app.on_event("startup")
def startup():
    global _sensor_df
    _load_artifacts()
    _sensor_df = pd.read_csv(DATA_DIR / "sensor_data.csv")


# ------------------------------------------------------------- schemas ----
class LaporanIn(BaseModel):
    kecamatan: Literal["Gubeng", "Wonokromo", "Tegalsari"]
    jenis_kejadian: Literal["banjir", "genangan", "pohon_tumbang", "lainnya"]
    deskripsi: str = Field(..., max_length=500)
    lat: float
    lon: float
    anonim: bool = True


class LaporanOut(BaseModel):
    id: str
    waktu: str
    kecamatan: str
    jenis_kejadian: str
    deskripsi: str
    status_verifikasi: Literal["terverifikasi", "menunggu", "berpotensi_hoaks"]
    skor_relevansi: float
    skor_kredibilitas: float


# --------------------------------------------------------------- utils ----
def _latest_sensor_row(kecamatan: str) -> pd.Series:
    sub = _sensor_df[_sensor_df["kecamatan"] == kecamatan]
    if sub.empty:
        raise HTTPException(404, f"Data sensor untuk {kecamatan} tidak ditemukan")
    return sub.sort_values(["hari_ke", "jam"]).iloc[-1]


def _predict_risk(row: pd.Series) -> dict:
    X = row[SENSOR_FEATURES].to_frame().T
    proba = _models["sensor_model"].predict_proba(X)[0]
    label = _models["label_encoder"].inverse_transform([np.argmax(proba)])[0]
    classes = _models["label_encoder"].classes_
    return {"label": label, "proba": {c: round(float(p), 4) for c, p in zip(classes, proba)}}


# -------------------------------------------------------------- routes ----
@app.get("/api/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}


@app.get("/api/risk/current")
def risk_current(kecamatan: Optional[str] = None):
    """Skor risiko genangan terkini per kecamatan (atau semua jika kosong)."""
    targets = [kecamatan] if kecamatan else list(KECAMATAN_COORDS.keys())
    out = []
    for kec in targets:
        row = _latest_sensor_row(kec)
        risk = _predict_risk(row)
        out.append({
            "kecamatan": kec,
            **KECAMATAN_COORDS[kec],
            "risk_label": risk["label"],
            "risk_proba": risk["proba"],
            "curah_hujan_mm": row["curah_hujan_mm"],
            "curah_hujan_3hari_mm": row["curah_hujan_3hari_mm"],
            "tinggi_muka_air_cm": row["tinggi_muka_air_cm"],
            "laporan_warga_count": int(row["laporan_warga_count"]),
            "diperbarui": datetime.utcnow().isoformat(),
        })
    return out


@app.get("/api/risk/explain")
def risk_explain(kecamatan: str):
    """Kontribusi tiap fitur (SHAP) terhadap skor risiko — mengisi lapisan
    explainability pada proposal (bagian 4.1 & mockup Gambar 4)."""
    row = _latest_sensor_row(kecamatan)
    X = row[SENSOR_FEATURES].to_frame().T
    explainer = _models["shap_explainer"]
    sv = explainer.shap_values(X)
    sv = sv[2] if isinstance(sv, list) else sv[:, :, 2]  # kelas "tinggi"
    contrib = sorted(
        [{"fitur": f, "kontribusi": round(float(v), 4)} for f, v in zip(SENSOR_FEATURES, sv[0])],
        key=lambda d: abs(d["kontribusi"]), reverse=True,
    )
    risk = _predict_risk(row)
    narasi = ", ".join(f"{c['fitur'].replace('_', ' ')}" for c in contrib[:2] if c["kontribusi"] > 0)
    return {
        "kecamatan": kecamatan,
        "risk_label": risk["label"],
        "kontribusi_fitur": contrib,
        "narasi": f"Risiko {risk['label']} terutama dipengaruhi oleh {narasi or 'kondisi stabil'}.",
    }


@app.get("/api/sensors/history")
def sensors_history(kecamatan: str, n_hari: int = 14):
    sub = _sensor_df[_sensor_df["kecamatan"] == kecamatan].sort_values(["hari_ke", "jam"])
    max_hari = sub["hari_ke"].max()
    sub = sub[sub["hari_ke"] > max_hari - n_hari]
    daily = sub.groupby("hari_ke").agg(
        curah_hujan_mm=("curah_hujan_mm", "mean"),
        tinggi_muka_air_cm=("tinggi_muka_air_cm", "mean"),
        laporan_warga_count=("laporan_warga_count", "sum"),
    ).reset_index()
    return daily.to_dict(orient="records")


@app.post("/api/laporan", response_model=LaporanOut)
def submit_laporan(payload: LaporanIn):
    """Warga mengirim laporan kejadian; teks dianalisis oleh cabang teks
    (relevansi & kredibilitas) sebelum masuk antrean verifikasi petugas."""
    vec = _models["text_vectorizer"].transform([payload.deskripsi])
    p_rel = float(_models["text_relevan_clf"].predict_proba(vec)[0][1])
    p_cred = float(_models["text_kredibel_clf"].predict_proba(vec)[0][1])

    if p_rel < 0.4:
        status = "menunggu"
    elif p_cred < 0.4:
        status = "berpotensi_hoaks"
    elif p_cred >= 0.7 and p_rel >= 0.7:
        status = "terverifikasi"
    else:
        status = "menunggu"

    laporan = {
        "id": str(uuid.uuid4())[:8],
        "waktu": datetime.utcnow().isoformat(),
        "kecamatan": payload.kecamatan,
        "jenis_kejadian": payload.jenis_kejadian,
        "deskripsi": payload.deskripsi,
        "status_verifikasi": status,
        "skor_relevansi": round(p_rel, 3),
        "skor_kredibilitas": round(p_cred, 3),
        "anonim": payload.anonim,
        "lat": payload.lat, "lon": payload.lon,
    }
    _laporan_store.insert(0, laporan)
    return laporan


@app.get("/api/laporan", response_model=list[LaporanOut])
def list_laporan(kecamatan: Optional[str] = None, limit: int = 50):
    items = _laporan_store
    if kecamatan:
        items = [l for l in items if l["kecamatan"] == kecamatan]
    return items[:limit]


@app.patch("/api/laporan/{laporan_id}/verifikasi")
def verifikasi_laporan(laporan_id: str, status: Literal["terverifikasi", "menunggu", "berpotensi_hoaks"]):
    for l in _laporan_store:
        if l["id"] == laporan_id:
            l["status_verifikasi"] = status
            return l
    raise HTTPException(404, "Laporan tidak ditemukan")


@app.get("/api/dashboard/summary")
def dashboard_summary():
    t0 = time.perf_counter()
    risks = risk_current()
    inferensi_ms = round((time.perf_counter() - t0) * 1000, 2)

    n_high = sum(1 for r in risks if r["risk_label"] == "tinggi")
    return {
        "sensor_aktif": len(KECAMATAN_COORDS) * 2,
        "laporan_24jam": len(_laporan_store),
        "wilayah_risiko_tinggi": n_high,
        "akurasi_model": _read_metric("sensor_branch", "accuracy"),
        "f1_model": _read_metric("sensor_branch", "f1_macro"),
        "waktu_inferensi_ms": inferensi_ms,
        "risiko_per_wilayah": risks,
    }


def _read_metric(branch, key):
    import json
    try:
        with open(MODELS_DIR / "summary_metrics.json") as f:
            return json.load(f)[branch][key]
    except Exception:
        return None
