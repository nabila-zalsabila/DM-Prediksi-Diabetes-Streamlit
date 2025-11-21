import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import json

# ============================================================
# CONFIG
# ============================================================

BASE = os.path.dirname(__file__)

MODEL_LOG = os.path.join(BASE, "model_logistic.joblib")
MODEL_RF  = os.path.join(BASE, "model_rf.joblib")
MODEL_VOT = os.path.join(BASE, "model_voting.joblib")
SCALER    = os.path.join(BASE, "scaler.joblib")
DEFAULTS  = os.path.join(BASE, "defaults.pkl")
SUMMARY   = os.path.join(BASE, "summary.json")

# ============================================================
# LOAD ARTIFACTS
# ============================================================

def load(path):
    if os.path.exists(path):
        return joblib.load(path)
    return None

model_log = load(MODEL_LOG)
model_rf  = load(MODEL_RF)
model_vot = load(MODEL_VOT)
scaler    = load(SCALER)

try:
    defaults = load(DEFAULTS)
except:
    defaults = {"HbA1c_level": 0.0, "blood_glucose_level": 0.0}

# Fitur teknis (untuk model)
features = ["HbA1c_level", "blood_glucose_level"]

# Mapping nama fitur menjadi bahasa sederhana
feature_map = {
    "HbA1c_level": "Kadar HbA1c",
    "blood_glucose_level": "Gula Darah"
}

# ============================================================
# UI CONFIG
# ============================================================

st.set_page_config(page_title="Prediksi Diabetes", layout="wide")
st.title("🩺 Prediksi Diabetes Menggunakan 2 Fitur Klinis Sederhana")

st.write("""
Aplikasi ini memprediksi apakah seseorang berpotensi menderita diabetes berdasarkan **2 indikator klinis utama**:
- **Kadar HbA1c**
- **Gula Darah**

Model menggunakan **Ensemble Voting** (Logistic + Random Forest) untuk akurasi lebih tinggi.
""")

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Pilih Model")
mode = st.sidebar.selectbox(
    "Model yang digunakan:",
    ["Logistic Regression", "Random Forest", "Voting Ensemble"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Akurasi Model")

try:
    with open(SUMMARY, "r") as f:
        summary = json.load(f)

    st.sidebar.success(f"Logistic Regression : {summary['accuracy']['logistic']:.4f}")
    st.sidebar.success(f"Random Forest       : {summary['accuracy']['rf']:.4f}")
    st.sidebar.success(f"Voting Ensemble     : {summary['accuracy']['voting']:.4f}")

except:
    st.sidebar.warning("File summary.json tidak ditemukan.")

# ============================================================
# INPUT FORM
# ============================================================

st.subheader("📥 Input Nilai Fitur")
st.write("Gunakan nilai klinis yang biasanya tersedia dari hasil pemeriksaan kesehatan.")

with st.form("form_input"):
    col1, col2 = st.columns(2)

    val1 = col1.number_input(
        feature_map["HbA1c_level"],
        value=float(defaults.get("HbA1c_level", 0.0)),
        format="%.2f"
    )

    val2 = col2.number_input(
        feature_map["blood_glucose_level"],
        value=float(defaults.get("blood_glucose_level", 0.0)),
        format="%.2f"
    )

    submit = st.form_submit_button("🔮 Prediksi Diabetes")

# ============================================================
# PREDIKSI
# ============================================================

if submit:
    X = pd.DataFrame([[val1, val2]], columns=features)

    # Scaling
    try:
        Xs = scaler.transform(X)
    except:
        st.error("Terjadi kesalahan saat scaling input.")
        Xs = X.values

    # Model selection
    pred = None
    if mode == "Logistic Regression":
        pred = model_log.predict(Xs)[0]
    elif mode == "Random Forest":
        pred = model_rf.predict(Xs)[0]
    else:
        pred = model_vot.predict(Xs)[0]

    # Interpretasi label
    hasil = "Tidak Diabetes" if pred == 0 else "Diabetes"

    st.success(f"🔍 **Hasil Prediksi:** {hasil}")
    st.write("Label numerik:", pred)

st.markdown("---")
st.caption("Aplikasi prediksi diabetes — Dibuat oleh Nabila Zalsabila Hafnul")