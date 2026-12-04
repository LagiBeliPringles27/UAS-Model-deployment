import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

st.set_page_config(
    page_title="Prediksi Risiko Kecanduan Smartphone | Kelompok 4",
    page_icon="📱",
    layout="wide"
)

NUM_COLS = [
    "age", "daily_screen_time_hours", "social_media_hours",
    "gaming_hours", "work_study_hours", "sleep_hours",
    "notifications_per_day", "app_opens_per_day", "weekend_screen_time"
]

FEATURE_COLS = [
    "age", "gender", "daily_screen_time_hours", "social_media_hours",
    "gaming_hours", "work_study_hours", "sleep_hours",
    "notifications_per_day", "app_opens_per_day", "weekend_screen_time",
    "stress_level", "academic_work_impact"
]


@st.cache_resource
def load_or_train_model():
    """Memuat pipeline terbaik (.joblib); jika tidak tersedia/beda versi, latih ulang dari CSV."""
    for path in ["best_model_pipeline.joblib", os.path.join("outputs", "best_model_pipeline.joblib")]:
        if os.path.exists(path):
            try:
                return joblib.load(path), f"Dimuat dari `{path}`"
            except Exception:
                pass

    csv_candidates = [
        "Group4_FinalProject_Dataset.csv",
        "Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv"
    ]
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
    if csv_path is None:
        raise FileNotFoundError(
            "File 'best_model_pipeline.joblib' maupun dataset CSV tidak ditemukan di direktori aplikasi."
        )

    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
    X = df[FEATURE_COLS].copy()
    y = df["addicted_label"].copy()

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("ord_stress", OrdinalEncoder(categories=[["Low", "Medium", "High"]]), ["stress_level"]),
            ("bin_impact", OrdinalEncoder(categories=[["No", "Yes"]]), ["academic_work_impact"]),
            ("nom_gender", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), ["gender"])
        ],
        remainder="drop"
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=2,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        ))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline, f"Dilatih otomatis dari `{csv_path}`"


# ==============================================================================
# SIDEBAR — INFORMASI PROJECT
# ==============================================================================
with st.sidebar:
    st.header("IS389 Data Analysis")
    st.subheader("Kelompok 4 — UMN")
    st.markdown(
        """
        **Anggota Kelompok:**
        - Centrino Gibran Sennova (`00000150168`)
        - Septian Tri Cahyadi (`00000144510`)
        - MF. Rangga Putra (`00000134529`)

        **Ringkasan Model:**
        - **Metode:** Binary Classification
        - **Model Terbaik:** Random Forest (Tuned)
        - **Dataset:** Smartphone Usage & Addiction Prediction (7.500 baris, Kaggle)
        """
    )
    st.info(
        "Catatan: Aplikasi ini merupakan prototipe skrining awal berbasis data sintetis "
        "untuk keperluan akademis, bukan alat diagnosis medis atau klinis."
    )

# ==============================================================================
# HALAMAN UTAMA
# ==============================================================================
st.title("📱 Prediksi Risiko Kecanduan Smartphone")
st.write(
    "Masukkan profil pola penggunaan smartphone harian Anda di bawah ini untuk memprediksi "
    "status risiko kecanduan (`addicted_label`) beserta tingkat probabilitasnya."
)

try:
    model, model_source = load_or_train_model()
    st.caption(f"Status Model: Siap digunakan ({model_source})")
except Exception as err:
    st.error(f"Gagal menyiapkan model: {err}")
    st.stop()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Demografi & Durasi Layar")
        age = st.slider("Usia (tahun)", min_value=18, max_value=35, value=22)
        gender = st.selectbox("Jenis Kelamin", options=["Female", "Male", "Other"])
        daily_screen_time = st.slider(
            "Durasi Layar Harian (jam/hari)", min_value=3.0, max_value=12.0, value=7.5, step=0.1
        )
        weekend_screen_time = st.slider(
            "Durasi Layar Akhir Pekan (jam/hari)", min_value=3.5, max_value=15.0, value=9.2, step=0.1
        )
        social_media_hours = st.slider(
            "Durasi Media Sosial (jam/hari)", min_value=0.5, max_value=6.0, value=3.3, step=0.1
        )
        gaming_hours = st.slider(
            "Durasi Bermain Gim (jam/hari)", min_value=0.0, max_value=4.0, value=2.0, step=0.1
        )

    with col2:
        st.subheader("Aktivitas, Tidur & Dampak")
        work_study_hours = st.slider(
            "Durasi Kerja / Belajar (jam/hari)", min_value=0.5, max_value=6.0, value=3.2, step=0.1
        )
        sleep_hours = st.slider(
            "Durasi Tidur Harian (jam/hari)", min_value=4.5, max_value=9.0, value=6.7, step=0.1
        )
        notifications_per_day = st.slider(
            "Jumlah Notifikasi per Hari", min_value=20, max_value=250, value=134, step=1
        )
        app_opens_per_day = st.slider(
            "Frekuensi Buka Aplikasi per Hari", min_value=15, max_value=180, value=98, step=1
        )
        stress_level = st.selectbox("Tingkat Stres", options=["Low", "Medium", "High"], index=1)
        academic_work_impact = st.selectbox(
            "Dampak pada Performa Akademik / Kerja", options=["No", "Yes"]
        )

    submitted = st.form_submit_button("Prediksi Risiko Kecanduan", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "daily_screen_time_hours": daily_screen_time,
        "social_media_hours": social_media_hours,
        "gaming_hours": gaming_hours,
        "work_study_hours": work_study_hours,
        "sleep_hours": sleep_hours,
        "notifications_per_day": notifications_per_day,
        "app_opens_per_day": app_opens_per_day,
        "weekend_screen_time": weekend_screen_time,
        "stress_level": stress_level,
        "academic_work_impact": academic_work_impact
    }])

    prediction = int(model.predict(input_df)[0])
    prob_addicted = float(model.predict_proba(input_df)[0][1])

    st.divider()
    st.subheader("Hasil Prediksi")

    res_col1, res_col2 = st.columns([2, 1])
    with res_col1:
        if prediction == 1:
            st.error("**Status: Berisiko Kecanduan Smartphone (Label = 1)**")
            st.write(
                "Pola penggunaan smartphone yang dimasukkan menunjukkan indikasi risiko kecanduan. "
                "Faktor pendorong utama pada model adalah durasi media sosial, durasi layar harian, "
                "dan durasi layar akhir pekan."
            )
        else:
            st.success("**Status: Tidak Berisiko Kecanduan Smartphone (Label = 0)**")
            st.write(
                "Pola penggunaan smartphone Anda berada dalam batas wajar berdasarkan pola data latih. "
                "Pertahankan keseimbangan durasi layar, media sosial, dan waktu istirahat."
            )
        st.progress(min(max(prob_addicted, 0.0), 1.0))

    with res_col2:
        st.metric(label="Probabilitas Kecanduan", value=f"{prob_addicted * 100:.2f}%")
        st.metric(label="Probabilitas Normal", value=f"{(1 - prob_addicted) * 100:.2f}%")

    # Perbandingan 3 fitur paling berpengaruh terhadap rata-rata kelompok Tidak Kecanduan pada dataset
    st.subheader("Perbandingan 3 Indikator Utama vs Rata-rata Kelompok Normal (Dataset)")
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Media Sosial (jam/hari)",
        f"{social_media_hours:.1f} jam",
        delta=f"{social_media_hours - 2.25:+.2f} jam vs Normal (2,25)",
        delta_color="inverse"
    )
    m2.metric(
        "Layar Harian (jam/hari)",
        f"{daily_screen_time:.1f} jam",
        delta=f"{daily_screen_time - 5.16:+.2f} jam vs Normal (5,16)",
        delta_color="inverse"
    )
    m3.metric(
        "Layar Akhir Pekan (jam/hari)",
        f"{weekend_screen_time:.1f} jam",
        delta=f"{weekend_screen_time - 6.90:+.2f} jam vs Normal (6,90)",
        delta_color="inverse"
    )
