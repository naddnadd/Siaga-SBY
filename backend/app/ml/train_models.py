"""
Pipeline pelatihan model SIAGA-SBY (sesuai proposal bagian 4.1 Arsitektur Sistem):

  1. Cabang numerik (sensor)  -> RandomForest & XGBoost, dipilih yang terbaik
  2. Cabang teks (laporan)    -> TF-IDF + Regresi Logistik sebagai *stand-in*
     ringan untuk distilled-IndoBERT. Model transformer penuh membutuhkan
     bobot pra-latih berukuran ratusan MB yang tidak dapat diunduh pada
     lingkungan pelatihan ini (tanpa akses HuggingFace Hub). Arsitektur
     modul `text_branch.py` dirancang agar `vectorizer+clf` dapat diganti
     langsung dengan wrapper distilled-IndoBERT tanpa mengubah API/kontrak
     fusion layer (lihat README).
  3. Fusion layer             -> MLP kecil menggabungkan [risk_proba_sensor,
     relevansi_teks, kredibilitas_teks, kepadatan_laporan] -> skor risiko akhir
  4. Explainability            -> SHAP TreeExplainer pada model sensor,
     kontribusi fitur disimpan untuk endpoint /api/risk/explain

Jalankan: python -m app.ml.train_models
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                              roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from app.data.data_gen import generate_sensor_data, generate_text_reports

BASE = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE / "models"
DATA_DIR = BASE / "data"
MODELS_DIR.mkdir(exist_ok=True)

SENSOR_FEATURES = [
    "curah_hujan_mm", "curah_hujan_3hari_mm", "tinggi_muka_air_cm",
    "laporan_warga_count", "drainase_factor",
]


def train_sensor_branch(df: pd.DataFrame) -> dict:
    le = LabelEncoder()
    y = le.fit_transform(df["risk_label"])
    X = df[SENSOR_FEATURES]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1,
        class_weight="balanced_subsample")
    rf.fit(X_train, y_train)

    from sklearn.utils.class_weight import compute_sample_weight
    sw_train = compute_sample_weight("balanced", y_train)
    xgb = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.08, random_state=42,
        eval_metric="mlogloss", n_jobs=-1)
    xgb.fit(X_train, y_train, sample_weight=sw_train)

    results = {}
    for name, model in [("random_forest", rf), ("xgboost", xgb)]:
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)
        results[name] = {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
            "roc_auc_ovr": round(roc_auc_score(y_test, proba, multi_class="ovr"), 4),
            "report": classification_report(y_test, pred, target_names=le.classes_, output_dict=True),
        }

    best_name = max(results, key=lambda k: results[k]["f1_macro"])
    best_model = rf if best_name == "random_forest" else xgb
    print(f"[sensor] model terbaik: {best_name} (f1_macro={results[best_name]['f1_macro']})")

    # SHAP explainability (bekerja untuk RF & XGBoost via TreeExplainer)
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test.iloc[:200])
    sv = shap_values[2] if isinstance(shap_values, list) else shap_values[:, :, 2]  # kelas "tinggi"

    plt.figure()
    shap.summary_plot(sv, X_test.iloc[:200], feature_names=SENSOR_FEATURES, show=False)
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "shap_summary.png", dpi=140)
    plt.close()

    mean_abs_shap = np.abs(sv).mean(axis=0)
    global_importance = dict(zip(SENSOR_FEATURES, [round(float(v), 5) for v in mean_abs_shap]))

    joblib.dump(best_model, MODELS_DIR / "sensor_model.joblib")
    joblib.dump(le, MODELS_DIR / "label_encoder.joblib")
    joblib.dump(explainer, MODELS_DIR / "shap_explainer.joblib")

    with open(MODELS_DIR / "sensor_metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results,
                    "global_feature_importance": global_importance}, f, indent=2)

    return {"best_model": best_name, "metrics": results[best_name],
            "global_importance": global_importance}


def train_text_branch(df: pd.DataFrame) -> dict:
    X_train, X_test, y_rel_train, y_rel_test, y_cred_train, y_cred_test = train_test_split(
        df["teks"], df["relevan"], df["kredibel"], test_size=0.2, random_state=42,
        stratify=df["relevan"])

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=1)
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)

    clf_relevan = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf_relevan.fit(Xtr, y_rel_train)
    acc_rel = accuracy_score(y_rel_test, clf_relevan.predict(Xte))
    f1_rel = f1_score(y_rel_test, clf_relevan.predict(Xte))

    # kredibilitas hanya relevan dinilai pada laporan yang relevan
    mask_train = y_rel_train == 1
    mask_test = y_rel_test == 1
    clf_kredibel = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf_kredibel.fit(Xtr[mask_train.values], y_cred_train[mask_train])
    acc_cred = accuracy_score(y_cred_test[mask_test], clf_kredibel.predict(Xte[mask_test.values]))
    f1_cred = f1_score(y_cred_test[mask_test], clf_kredibel.predict(Xte[mask_test.values]))

    joblib.dump(vectorizer, MODELS_DIR / "text_vectorizer.joblib")
    joblib.dump(clf_relevan, MODELS_DIR / "text_relevan_clf.joblib")
    joblib.dump(clf_kredibel, MODELS_DIR / "text_kredibel_clf.joblib")

    metrics = {
        "relevansi": {"accuracy": round(acc_rel, 4), "f1": round(f1_rel, 4)},
        "kredibilitas": {"accuracy": round(acc_cred, 4), "f1": round(f1_cred, 4)},
    }
    with open(MODELS_DIR / "text_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[text] relevansi f1={metrics['relevansi']['f1']}  kredibilitas f1={metrics['kredibilitas']['f1']}")
    return metrics


def train_fusion_layer(sensor_df: pd.DataFrame, sensor_model, label_encoder, text_vectorizer,
                        text_relevan_clf, text_kredibel_clf, text_df: pd.DataFrame) -> dict:
    """Fusion MLP: gabungkan skor cabang sensor + agregat cabang teks per
    kecamatan/hari menjadi satu fitur tambahan, lalu prediksi ulang label
    risiko akhir (mensimulasikan lapisan fusi pada arsitektur proposal)."""
    rng = np.random.default_rng(7)
    target_n = min(sensor_df["risk_label"].value_counts().max(), 3000)
    sample = (sensor_df.groupby("risk_label", group_keys=False)[sensor_df.columns]
              .apply(lambda g: g.sample(n=target_n, replace=len(g) < target_n, random_state=7)))
    sample = sample.reset_index(drop=True)

    sensor_proba = sensor_model.predict_proba(sample[SENSOR_FEATURES])
    # --- sinyal teks NYATA, dari model yang sudah dilatih di train_text_branch ---
    vec_all = text_vectorizer.transform(text_df["teks"])
    p_relevan_all = text_relevan_clf.predict_proba(vec_all)[:, 1]
    p_kredibel_all = text_kredibel_clf.predict_proba(vec_all)[:, 1]
    text_scored = text_df.assign(p_relevan=p_relevan_all, p_kredibel=p_kredibel_all)

    # agregasi: rata-rata skor relevansi & kredibilitas laporan PER KECAMATAN
    agg = text_scored.groupby("kecamatan")[["p_relevan", "p_kredibel"]].mean()
    # cocokkan urutan baris agg dengan urutan kecamatan di 'sample'
    agg_aligned = sample["kecamatan"].map(agg["p_relevan"]).fillna(0.5).values
    kredibel_aligned = sample["kecamatan"].map(agg["p_kredibel"]).fillna(0.5).values

    fusion_X = np.column_stack([
        sensor_proba,                                   # 3 kolom: rendah/sedang/tinggi
        agg_aligned,                                     # skor relevansi laporan teks (rata-rata per kecamatan)
        kredibel_aligned,                                 # skor kredibilitas laporan teks (rata-rata per kecamatan)
        (sample["laporan_warga_count"].clip(0, 20) / 20).values,
    ])

    fusion_y = label_encoder.transform(sample["risk_label"])

    Xtr, Xte, ytr, yte = train_test_split(fusion_X, fusion_y, test_size=0.2,
                                           random_state=42, stratify=fusion_y)
    mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1000, random_state=42,
                         early_stopping=True)
    mlp.fit(Xtr, ytr)
    acc = accuracy_score(yte, mlp.predict(Xte))
    f1 = f1_score(yte, mlp.predict(Xte), average="macro")

    joblib.dump(mlp, MODELS_DIR / "fusion_mlp.joblib")
    metrics = {"accuracy": round(acc, 4), "f1_macro": round(f1, 4),
                "n_features": fusion_X.shape[1]}
    with open(MODELS_DIR / "fusion_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[fusion] accuracy={metrics['accuracy']}  f1_macro={metrics['f1_macro']}")
    return metrics


def main():
    print("Membuat data sintetis...")
    sensor_df = generate_sensor_data()
    text_df = generate_text_reports()

    print("\n== Melatih cabang sensor (RandomForest vs XGBoost) ==")
    sensor_result = train_sensor_branch(sensor_df)

    print("\n== Melatih cabang teks (TF-IDF + LogisticRegression) ==")
    text_result = train_text_branch(text_df)

    print("\n== Melatih fusion layer (MLP) ==")
    sensor_model = joblib.load(MODELS_DIR / "sensor_model.joblib")
    le = joblib.load(MODELS_DIR / "label_encoder.joblib")
    vec = joblib.load(MODELS_DIR / "text_vectorizer.joblib")
    rel_clf = joblib.load(MODELS_DIR / "text_relevan_clf.joblib")
    cred_clf = joblib.load(MODELS_DIR / "text_kredibel_clf.joblib")
    fusion_result = train_fusion_layer(sensor_df, sensor_model, le, vec, rel_clf, cred_clf, text_df)

    summary = {"sensor_branch": sensor_result["metrics"],
                "sensor_best_model": sensor_result["best_model"],
                "text_branch": text_result,
                "fusion_layer": fusion_result}
    with open(MODELS_DIR / "summary_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSelesai. Semua model & metrik disimpan di app/models/")


if __name__ == "__main__":
    main()
