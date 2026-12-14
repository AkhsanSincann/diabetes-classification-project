import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

st.set_page_config(
    page_title="Diabetes Insight | Machine Learning",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- CSS ----------
def load_css():
    css_path = Path(__file__).parent / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

load_css()

DATA_PATH = Path(__file__).parent / "data" / "diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
TARGET = "Diabetes_binary"

FEATURE_INFO = {
    "HighBP": "Tekanan darah tinggi (0 = tidak, 1 = ya)",
    "HighChol": "Kolesterol tinggi (0 = tidak, 1 = ya)",
    "CholCheck": "Pemeriksaan kolesterol dalam 5 tahun terakhir",
    "BMI": "Indeks massa tubuh",
    "Smoker": "Memiliki riwayat merokok (0/1)",
    "Stroke": "Pernah mengalami stroke (0/1)",
    "HeartDiseaseorAttack": "Riwayat penyakit jantung/serangan jantung (0/1)",
    "PhysActivity": "Aktivitas fisik (0/1)",
    "Fruits": "Konsumsi buah minimal sekali sehari (0/1)",
    "Veggies": "Konsumsi sayuran minimal sekali sehari (0/1)",
    "HvyAlcoholConsump": "Konsumsi alkohol berat (0/1)",
    "AnyHealthcare": "Memiliki akses layanan kesehatan (0/1)",
    "NoDocbcCost": "Tidak mengunjungi dokter karena biaya (0/1)",
    "GenHlth": "Kondisi kesehatan umum (1 sangat baik – 5 buruk)",
    "MentHlth": "Jumlah hari kesehatan mental buruk dalam 30 hari terakhir",
    "PhysHlth": "Jumlah hari kesehatan fisik buruk dalam 30 hari terakhir",
    "DiffWalk": "Kesulitan berjalan/menaiki tangga (0/1)",
    "Sex": "Kategori jenis kelamin sesuai pengkodean dataset (0/1)",
    "Age": "Kelompok usia berkode 1–13",
    "Education": "Tingkat pendidikan berkode 1–6",
    "Income": "Kelompok pendapatan berkode 1–8"
}
BINARY_COLS = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"
]

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)

def get_data():
    default_df = load_data()
    with st.sidebar:
        st.markdown("### 📂 Sumber data")
        uploaded = st.file_uploader("Unggah dataset CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.sidebar.success("Dataset berhasil dimuat.")
        except Exception as e:
            st.sidebar.error(f"CSV tidak dapat dibaca: {e}")
            return default_df
    else:
        df = default_df
    if df is None:
        st.error("Dataset belum ditemukan. Letakkan CSV di folder data/ atau unggah melalui sidebar.")
        st.stop()
    if TARGET not in df.columns:
        st.error(f"Kolom target '{TARGET}' tidak ditemukan dalam dataset.")
        st.stop()
    return df

def train_model(df, model_name, use_pca=False, optimize=False):
    X = df.drop(columns=[TARGET]).copy()
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "Support Vector Machine (RBF)": SVC(
            C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=42
        )
    }
    estimator = models[model_name]
    steps = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.95, random_state=42)))
    steps.append(("model", estimator))
    pipe = Pipeline(steps)

    if optimize and model_name == "Random Forest":
        grid = GridSearchCV(
            pipe,
            {
                "model__n_estimators": [150, 250],
                "model__max_depth": [None, 12],
                "model__min_samples_split": [2, 5]
            },
            cv=3, scoring="recall", n_jobs=-1
        )
        grid.fit(X_train, y_train)
        fitted = grid.best_estimator_
        best_params = grid.best_params_
    else:
        fitted = pipe.fit(X_train, y_train)
        best_params = None

    pred = fitted.predict(X_test)
    probability = fitted.predict_proba(X_test)[:, 1] if hasattr(fitted, "predict_proba") else None
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probability) if probability is not None else np.nan
    }
    return fitted, X.columns.tolist(), X_test, y_test, pred, probability, metrics, best_params

df = get_data()
missing_features = [c for c in df.columns if c != TARGET]
if len(missing_features) != 21:
    st.warning(f"Dataset memiliki {len(missing_features)} fitur prediktor. Periksa kembali struktur dataset yang digunakan.")

with st.sidebar:
    st.markdown("---")
    st.markdown("## 🩺 Diabetes Insight")
    st.caption("Machine Learning Learning Dashboard")
    page = st.radio(
        "NAVIGASI",
        [
            "Beranda", "Tentang Dataset", "Eksplorasi Data (EDA)",
            "Preprocessing", "Reduksi Dimensi (PCA)", "Optimasi Model",
            "Modelling & Evaluasi", "Prediksi Satu Pasien",
            "Prediksi Massal (CSV)", "Modul Belajar", "Kesimpulan & Saran"
        ],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.caption("Proyek akademik • BRFSS 2015")
    st.caption("Bukan alat diagnosis medis.")

# ---------- HOME ----------
if page == "Beranda":
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">HEALTHCARE • DATA SCIENCE • MACHINE LEARNING</div>
      <h1>Diabetes Classification</h1>
      <p>Analisis indikator kesehatan dan klasifikasi diabetes menggunakan pendekatan Machine Learning.</p>
      <span class="hero-tag">BRFSS 2015 • Binary Classification</span>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    n_rows, n_cols = df.shape
    class_counts = df[TARGET].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sampel", f"{n_rows:,}".replace(",", "."))
    c2.metric("Fitur Prediktor", f"{n_cols-1}")
    c3.metric("Missing Value", f"{int(df.isna().sum().sum())}")
    c4.metric("Kelas Target", "2")
    st.markdown("## Gambaran proyek")
    st.markdown("""
    Proyek ini menggunakan dataset **Diabetes Health Indicators (BRFSS 2015)**.
    Target `Diabetes_binary` memiliki dua kelas: **0 = tidak diabetes** dan
    **1 = diabetes**. Model mempelajari pola dari indikator kesehatan dan
    karakteristik responden untuk memperkirakan kelas target.
    """)
    a, b = st.columns([1.15, 1])
    with a:
        st.markdown("### Alur pengerjaan")
        steps = [
            ("01", "Dataset", "Memahami sumber, fitur, dan target"),
            ("02", "EDA", "Memeriksa distribusi dan hubungan antarfitur"),
            ("03", "Preprocessing", "Pemisahan data dan standardisasi"),
            ("04", "PCA", "Mempelajari reduksi dimensi"),
            ("05", "Optimasi", "Mencari parameter model"),
            ("06", "Modelling", "Training dan evaluasi model"),
            ("07", "Prediksi", "Menguji data baru secara individual/massal")
        ]
        for no, title, desc in steps:
            st.markdown(f'<div class="step"><b>{no}</b><div><strong>{title}</strong><small>{desc}</small></div></div>', unsafe_allow_html=True)
    with b:
        st.markdown("### Distribusi kelas target")
        counts = df[TARGET].value_counts().reindex([0,1], fill_value=0)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.pie(counts.values, labels=["Tidak diabetes (0)", "Diabetes (1)"],
               autopct="%1.1f%%", startangle=90, wedgeprops={"width":0.42})
        ax.set_title("Komposisi kelas")
        st.pyplot(fig)
        plt.close(fig)
    st.info("Catatan: hasil prediksi model hanya untuk pembelajaran dan tidak boleh digunakan sebagai diagnosis atau pengganti konsultasi tenaga kesehatan.")

# ---------- DATASET ----------
elif page == "Tentang Dataset":
    st.title("Tentang Dataset")
    st.write("Dataset berisi indikator kesehatan dan faktor risiko yang berkaitan dengan status diabetes.")
    c1,c2,c3 = st.columns(3)
    c1.metric("Baris", f"{df.shape[0]:,}".replace(",", "."))
    c2.metric("Kolom", df.shape[1])
    c3.metric("Duplikasi", int(df.duplicated().sum()))
    st.markdown("### Preview data")
    st.dataframe(df.head(20), use_container_width=True)
    st.markdown("### Kamus fitur")
    dictionary = pd.DataFrame({
        "Nama fitur": df.columns,
        "Keterangan": ["Target: 0 = tidak diabetes, 1 = diabetes" if c == TARGET else FEATURE_INFO.get(c, "Fitur dataset") for c in df.columns],
        "Tipe data": [str(df[c].dtype) for c in df.columns]
    })
    st.dataframe(dictionary, use_container_width=True, hide_index=True)
    st.markdown("### Statistik deskriptif")
    st.dataframe(df.describe().T, use_container_width=True)

# ---------- EDA ----------
elif page == "Eksplorasi Data (EDA)":
    st.title("Eksplorasi Data (EDA)")
    st.write("EDA membantu memahami karakteristik data sebelum membangun model.")
    tab1, tab2, tab3, tab4 = st.tabs(["Target", "Distribusi fitur", "Korelasi", "Kualitas data"])
    with tab1:
        counts = df[TARGET].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(7,4))
        sns.barplot(x=["Tidak diabetes (0)", "Diabetes (1)"], y=counts.values, ax=ax)
        ax.set_ylabel("Jumlah sampel")
        ax.set_title("Distribusi kelas target")
        st.pyplot(fig); plt.close(fig)
        st.dataframe(counts.rename("Jumlah").to_frame(), use_container_width=True)
    with tab2:
        col = st.selectbox("Pilih fitur", missing_features, index=missing_features.index("BMI") if "BMI" in missing_features else 0)
        fig, ax = plt.subplots(figsize=(8,4))
        if df[col].nunique() <= 15:
            sns.countplot(data=df, x=col, hue=TARGET, ax=ax)
        else:
            sns.histplot(data=df, x=col, hue=TARGET, bins=30, kde=True, ax=ax, element="step")
        ax.set_title(f"Distribusi {col} berdasarkan target")
        st.pyplot(fig); plt.close(fig)
        st.caption(FEATURE_INFO.get(col, ""))
    with tab3:
        corr = df.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(12,9))
        sns.heatmap(corr, cmap="vlag", center=0, ax=ax, linewidths=.2)
        ax.set_title("Matriks korelasi fitur")
        st.pyplot(fig); plt.close(fig)
    with tab4:
        quality = pd.DataFrame({
            "Missing value": df.isna().sum(),
            "Persentase missing (%)": (df.isna().mean()*100).round(2),
            "Jumlah nilai unik": df.nunique()
        })
        st.dataframe(quality, use_container_width=True)
        st.metric("Total missing value", int(df.isna().sum().sum()))
        st.metric("Total baris duplikat", int(df.duplicated().sum()))
        st.caption("Baris duplikat perlu dianalisis terlebih dahulu; jangan menghapus otomatis tanpa mempertimbangkan konteks data.")

# ---------- PREPROCESSING ----------
elif page == "Preprocessing":
    st.title("Preprocessing")
    st.markdown("Tahap persiapan data sebelum pelatihan model.")
    st.markdown("### 1. Pemeriksaan data")
    st.code("""# Memisahkan fitur dan target
X = df.drop(columns=['Diabetes_binary'])
y = df['Diabetes_binary']

# Memeriksa missing value
df.isnull().sum()

# Memeriksa data duplikat
df.duplicated().sum()""", language="python")
    st.write(f"Missing value pada dataset saat ini: **{int(df.isna().sum().sum())}**.")
    st.markdown("### 2. Pembagian data")
    st.code("""from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)""", language="python")
    st.markdown("### 3. Standardisasi fitur")
    st.code("""from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)""", language="python")
    st.warning("StandardScaler hanya di-fit pada data training. Data testing ditransformasi menggunakan scaler yang sama untuk mencegah data leakage.")
    st.markdown("### 4. Ringkasan")
    st.write("Pipeline pada halaman Modelling menerapkan standardisasi di dalam pipeline sehingga proses fit scaler hanya menggunakan data training pada setiap proses evaluasi.")

# ---------- PCA ----------
elif page == "Reduksi Dimensi (PCA)":
    st.title("Reduksi Dimensi dengan PCA")
    st.write("Principal Component Analysis (PCA) merangkum variasi data ke dalam sejumlah komponen utama.")
    variance = st.slider("Target variansi kumulatif", 0.80, 0.99, 0.95, 0.01)
    X = df.drop(columns=[TARGET])
    scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=variance, random_state=42)
    transformed = pca.fit_transform(scaled)
    st.metric("Jumlah fitur awal", X.shape[1])
    st.metric("Jumlah komponen terpilih", transformed.shape[1])
    st.metric("Variansi kumulatif", f"{pca.explained_variance_ratio_.sum():.2%}")
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(np.cumsum(PCA().fit(scaled).explained_variance_ratio_), marker="o")
    ax.axhline(variance, linestyle="--", label=f"Target {variance:.0%}")
    ax.set_xlabel("Jumlah komponen"); ax.set_ylabel("Variansi kumulatif")
    ax.set_title("Cumulative explained variance"); ax.legend()
    st.pyplot(fig); plt.close(fig)
    st.code("""from sklearn.decomposition import PCA

pca = PCA(n_components=0.95)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)""", language="python")
    st.caption("PCA pada halaman ini merupakan eksplorasi. Untuk evaluasi yang bebas data leakage, PCA harus di-fit hanya pada data training, seperti opsi PCA di halaman Modelling.")

# ---------- OPTIMIZATION ----------
elif page == "Optimasi Model":
    st.title("Optimasi Model")
    st.write("Contoh pencarian hyperparameter menggunakan GridSearchCV dengan metrik recall.")
    st.markdown("""
    Pada klasifikasi diabetes, recall kelas positif menunjukkan proporsi responden
    berlabel diabetes yang berhasil dikenali model. Pemilihan metrik tetap perlu
    mempertimbangkan precision, false positive, dan konteks penggunaan.
    """)
    st.code("""from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

param_grid = {
    'model__n_estimators': [150, 250],
    'model__max_depth': [None, 12],
    'model__min_samples_split': [2, 5]
}

search = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring='recall',
    n_jobs=-1
)
search.fit(X_train, y_train)

print(search.best_params_)
print(search.best_score_)""", language="python")
    st.warning("Grid search dapat membutuhkan waktu dan memori. Pada aplikasi ini optimasi tersedia untuk Random Forest dan berjalan saat tombol training diaktifkan pada halaman Modelling & Evaluasi.")

# ---------- MODELLING ----------
elif page == "Modelling & Evaluasi":
    st.title("Modelling & Evaluasi")
    model_name = st.selectbox("Pilih algoritma", [
        "Logistic Regression", "K-Nearest Neighbors", "Decision Tree",
        "Random Forest", "Support Vector Machine (RBF)"
    ])
    use_pca = st.checkbox("Gunakan PCA (95% variansi)", value=False)
    optimize = st.checkbox("Jalankan GridSearchCV (khusus Random Forest)", value=False, disabled=(model_name != "Random Forest"))
    if st.button("🚀 Training dan evaluasi model", type="primary"):
        with st.spinner("Melatih model dan menghitung metrik..."):
            fitted, features, X_test, y_test, pred, prob, metrics, params = train_model(
                df, model_name, use_pca, optimize
            )
            st.session_state["trained_model"] = fitted
            st.session_state["trained_features"] = features
            st.session_state["trained_model_name"] = model_name
            st.session_state["trained_pca"] = use_pca
            st.session_state["metrics"] = metrics
            st.session_state["test_data"] = (X_test, y_test, pred, prob)
        st.success("Training selesai.")
    if "trained_model" in st.session_state:
        st.markdown(f"### Hasil: {st.session_state['trained_model_name']}")
        metrics = st.session_state["metrics"]
        cols = st.columns(5)
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name, f"{value:.4f}" if pd.notna(value) else "N/A")
        X_test, y_test, pred, prob = st.session_state["test_data"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Confusion Matrix")
            cm = confusion_matrix(y_test, pred, labels=[0,1])
            fig, ax = plt.subplots(figsize=(5,4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="crest",
                        xticklabels=["Prediksi 0","Prediksi 1"],
                        yticklabels=["Aktual 0","Aktual 1"], ax=ax)
            ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
            st.pyplot(fig); plt.close(fig)
        with c2:
            st.markdown("#### ROC Curve")
            if prob is not None:
                fpr, tpr, _ = roc_curve(y_test, prob)
                fig, ax = plt.subplots(figsize=(5,4))
                ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, prob):.3f}")
                ax.plot([0,1],[0,1],"--", color="gray")
                ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
                ax.legend()
                st.pyplot(fig); plt.close(fig)
            else:
                st.info("Model tidak menyediakan probabilitas kelas.")
        st.markdown("#### Classification Report")
        st.code(classification_report(y_test, pred, zero_division=0))
        if optimize and model_name == "Random Forest":
            st.write("Parameter terbaik:", st.session_state.get("best_params", "Lihat hasil GridSearchCV"))
        st.info("Simpan hasil eksperimen beserta random_state, pembagian data, dan konfigurasi model agar evaluasi dapat direproduksi.")
    else:
        st.info("Pilih konfigurasi model, lalu klik tombol training untuk melihat hasil evaluasi.")

# ---------- SINGLE PREDICTION ----------
elif page == "Prediksi Satu Pasien":
    st.title("Prediksi Satu Responden")
    st.warning("Simulasi akademik, bukan diagnosis medis. Masukkan nilai sesuai definisi dan pengkodean dataset.")
    if "trained_model" not in st.session_state:
        st.info("Latih model terlebih dahulu pada halaman Modelling & Evaluasi.")
    else:
        inputs = {}
        with st.form("single_prediction"):
            left, right = st.columns(2)
            for i, col in enumerate(st.session_state["trained_features"]):
                container = left if i % 2 == 0 else right
                with container:
                    if col in BINARY_COLS:
                        inputs[col] = st.selectbox(FEATURE_INFO.get(col, col), [0,1], key=f"single_{col}")
                    elif col == "BMI":
                        inputs[col] = st.number_input("BMI", min_value=10.0, max_value=100.0, value=27.0, step=0.5)
                    elif col in ["MentHlth", "PhysHlth"]:
                        inputs[col] = st.number_input(FEATURE_INFO[col], min_value=0, max_value=30, value=0)
                    elif col == "GenHlth":
                        inputs[col] = st.selectbox(FEATURE_INFO[col], [1,2,3,4,5], index=2)
                    elif col == "Age":
                        inputs[col] = st.selectbox(FEATURE_INFO[col], list(range(1,14)), index=5)
                    elif col == "Education":
                        inputs[col] = st.selectbox(FEATURE_INFO[col], list(range(1,7)), index=4)
                    elif col == "Income":
                        inputs[col] = st.selectbox(FEATURE_INFO[col], list(range(1,9)), index=4)
                    else:
                        inputs[col] = st.number_input(col, value=0.0)
            submitted = st.form_submit_button("Prediksi", type="primary")
        if submitted:
            row = pd.DataFrame([inputs])[st.session_state["trained_features"]]
            model = st.session_state["trained_model"]
            prediction = int(model.predict(row)[0])
            st.markdown("### Hasil prediksi model")
            if prediction == 1:
                st.error("Model memprediksi kelas 1: diabetes.")
            else:
                st.success("Model memprediksi kelas 0: tidak diabetes.")
            if hasattr(model, "predict_proba"):
                st.metric("Probabilitas kelas diabetes", f"{model.predict_proba(row)[0][1]:.2%}")
            st.caption("Hasil ini merupakan keluaran model statistik dan tidak menentukan kondisi medis seseorang.")

# ---------- BATCH PREDICTION ----------
elif page == "Prediksi Massal (CSV)":
    st.title("Prediksi Massal dari CSV")
    st.write("Unggah CSV berisi fitur prediktor dengan nama kolom yang sama seperti dataset training.")
    if "trained_model" not in st.session_state:
        st.info("Latih model terlebih dahulu pada halaman Modelling & Evaluasi.")
    else:
        file = st.file_uploader("Pilih file CSV untuk diprediksi", type=["csv"], key="batch_csv")
        if file is not None:
            incoming = pd.read_csv(file)
            features = st.session_state["trained_features"]
            missing = [c for c in features if c not in incoming.columns]
            if missing:
                st.error("Kolom berikut belum ada: " + ", ".join(missing))
            else:
                X_new = incoming[features].copy()
                if X_new.isna().any().any():
                    st.error("File memiliki missing value pada fitur prediktor. Bersihkan data terlebih dahulu.")
                else:
                    model = st.session_state["trained_model"]
                    incoming["Prediksi_Diabetes"] = model.predict(X_new).astype(int)
                    if hasattr(model, "predict_proba"):
                        incoming["Probabilitas_Diabetes"] = model.predict_proba(X_new)[:,1]
                    st.dataframe(incoming.head(100), use_container_width=True)
                    st.download_button(
                        "⬇️ Download hasil prediksi",
                        data=incoming.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_diabetes.csv",
                        mime="text/csv"
                    )

# ---------- LEARNING MODULE ----------
elif page == "Modul Belajar":
    st.title("Modul Belajar Machine Learning")
    st.write("Materi ringkas yang mengikuti alur proyek klasifikasi.")
    modules = [
        ("01 • Pengenalan masalah", "Klasifikasi adalah tugas memprediksi label kategori. Pada proyek ini target `Diabetes_binary` terdiri dari kelas 0 dan 1."),
        ("02 • Memahami dataset", "Kenali jumlah baris, fitur, tipe data, rentang nilai, arti kode kategori, dan distribusi target sebelum analisis."),
        ("03 • Exploratory Data Analysis", "Gunakan statistik deskriptif, grafik distribusi, pemeriksaan missing value, duplikasi, dan korelasi untuk memahami pola data."),
        ("04 • Preprocessing", "Pisahkan fitur dan target, lakukan train-test split secara stratified, dan standardisasi fitur numerik. Hindari data leakage."),
        ("05 • PCA", "PCA membentuk komponen baru yang merangkum variasi fitur. Standardisasi diperlukan karena skala fitur berbeda."),
        ("06 • Pemodelan", "Latih beberapa algoritma, misalnya Logistic Regression, KNN, Decision Tree, Random Forest, dan SVM, lalu bandingkan performanya."),
        ("07 • Evaluasi", "Accuracy mengukur prediksi benar secara keseluruhan; precision mengukur ketepatan prediksi positif; recall mengukur cakupan kelas positif; F1 adalah rata-rata harmonik precision dan recall."),
        ("08 • Optimasi", "GridSearchCV menguji kombinasi hyperparameter menggunakan validasi silang. Pilih scoring sesuai tujuan analisis."),
        ("09 • Prediksi", "Model terlatih dapat digunakan untuk memprediksi data baru jika nama fitur, urutan, dan pengkodean input sesuai dengan data training.")
    ]
    for title, body in modules:
        with st.expander(title, expanded=False):
            st.write(body)
    st.markdown("### Contoh alur kode dasar")
    st.code("""# 1. Load data
df = pd.read_csv('data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv')

# 2. Tentukan fitur dan target
X = df.drop(columns=['Diabetes_binary'])
y = df['Diabetes_binary']

# 3. Bagi data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 4. Buat pipeline dan latih model
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=1500))
])
pipeline.fit(X_train, y_train)

# 5. Evaluasi
pred = pipeline.predict(X_test)
print(classification_report(y_test, pred))""", language="python")

# ---------- CONCLUSION ----------
elif page == "Kesimpulan & Saran":
    st.title("Kesimpulan & Saran")
    st.markdown("### Kesimpulan awal berdasarkan struktur dataset")
    st.write(f"Dataset yang sedang dimuat memiliki **{df.shape[0]:,} baris** dan **{df.shape[1]-1} fitur prediktor** dengan target biner `{TARGET}`.".replace(",", "."))
    st.write(f"Jumlah missing value yang terdeteksi adalah **{int(df.isna().sum().sum())}**.")
    st.markdown("### Saran pengembangan")
    st.markdown("""
    - Bandingkan beberapa algoritma pada pembagian data yang sama.
    - Perhatikan recall dan precision kelas positif, bukan hanya accuracy.
    - Gunakan validasi silang dan tuning hyperparameter secara terkontrol.
    - Periksa potensi bias, kualitas label, serta keterbatasan data survei.
    - Lakukan validasi eksternal sebelum mempertimbangkan penggunaan di luar pembelajaran.
    """)
    if "metrics" in st.session_state:
        st.markdown("### Hasil model terakhir")
        st.dataframe(pd.DataFrame([st.session_state["metrics"]]), use_container_width=True)
    st.error("Website ini adalah proyek pembelajaran Machine Learning, bukan sistem diagnosis, skrining klinis, atau rekomendasi pengobatan.")
