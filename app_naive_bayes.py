"""
Aplikasi Klasifikasi Naive Bayes dengan Streamlit

Instalasi : pip install streamlit pandas numpy scikit-learn
Jalankan  : streamlit run app_naive_bayes.py
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import (BernoulliNB, CategoricalNB, GaussianNB,
                                 MultinomialNB)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (KBinsDiscretizer, MinMaxScaler,
                                   OneHotEncoder, OrdinalEncoder)

st.set_page_config(page_title="Aplikasi Naive Bayes", page_icon="📊", layout="wide")


# ---------------------------------------------------------------- Data
def data_play_tennis():
    kolom = ["Cuaca", "Suhu", "Kelembaban", "Angin", "Main"]
    baris = [
        ["Cerah", "Panas", "Tinggi", "Lemah", "Tidak"],
        ["Cerah", "Panas", "Tinggi", "Kuat", "Tidak"],
        ["Mendung", "Panas", "Tinggi", "Lemah", "Ya"],
        ["Hujan", "Sedang", "Tinggi", "Lemah", "Ya"],
        ["Hujan", "Dingin", "Normal", "Lemah", "Ya"],
        ["Hujan", "Dingin", "Normal", "Kuat", "Tidak"],
        ["Mendung", "Dingin", "Normal", "Kuat", "Ya"],
        ["Cerah", "Sedang", "Tinggi", "Lemah", "Tidak"],
        ["Cerah", "Dingin", "Normal", "Lemah", "Ya"],
        ["Hujan", "Sedang", "Normal", "Lemah", "Ya"],
        ["Cerah", "Sedang", "Normal", "Kuat", "Ya"],
        ["Mendung", "Sedang", "Tinggi", "Kuat", "Ya"],
        ["Mendung", "Panas", "Normal", "Lemah", "Ya"],
        ["Hujan", "Sedang", "Tinggi", "Kuat", "Tidak"],
    ]
    return pd.DataFrame(baris, columns=kolom)


def data_iris():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(iris.target_names)))
    return df.rename(columns={"target": "spesies"})


def baca_csv(file):
    """Membaca CSV; pemisah (koma/titik koma/tab) dideteksi otomatis."""
    try:
        return pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, sep=None, engine="python", encoding="latin-1")


# ---------------------------------------------------------------- Model
def buat_model(jenis, X, kolom_num, kolom_kat, alpha, n_bins):
    """Membuat pipeline: pra-pemrosesan + model Naive Bayes."""
    imputer = ("imputer", SimpleImputer(strategy="median"))
    transformers = []

    if jenis == "Categorical":
        if kolom_num:
            transformers.append(("num", Pipeline([
                imputer,
                ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal",
                                         strategy="uniform")),
            ]), kolom_num))
        kategori = [sorted(X[k].unique()) for k in kolom_kat]
        if kolom_kat:
            transformers.append(
                ("kat", OrdinalEncoder(categories=kategori), kolom_kat))
        min_kategori = [n_bins] * len(kolom_num) + [len(c) for c in kategori]
        model = CategoricalNB(alpha=alpha, min_categories=min_kategori)
    else:
        if kolom_num:
            langkah = [imputer]
            if jenis in ("Multinomial", "Bernoulli"):
                # Multinomial tidak menerima nilai negatif
                langkah.append(("skala", MinMaxScaler(clip=True)))
            transformers.append(("num", Pipeline(langkah), kolom_num))
        if kolom_kat:
            transformers.append(("kat", OneHotEncoder(
                handle_unknown="ignore", sparse_output=False), kolom_kat))
        model = {
            "Gaussian": GaussianNB(),
            "Multinomial": MultinomialNB(alpha=alpha),
            "Bernoulli": BernoulliNB(alpha=alpha, binarize=0.5),
        }[jenis]

    return Pipeline([("prep", ColumnTransformer(transformers)), ("nb", model)])


# ---------------------------------------------------------------- Tampilan
st.title("📊 Aplikasi Klasifikasi Naive Bayes")
st.write("Latih model, lihat evaluasinya, lalu prediksi data baru.")
with st.expander("Apa itu Naive Bayes?"):
    st.write("Metode klasifikasi berdasarkan Teorema Bayes, dengan asumsi setiap "
             "fitur saling bebas (independen) jika kelasnya diketahui.")
    st.latex(r"P(C \mid X) \propto P(C)\prod_{i=1}^{n} P(x_i \mid C)")

# --- Sidebar: sumber data
st.sidebar.header("1. Data")
sumber = st.sidebar.radio("Sumber data",
                          ["Contoh: Play Tennis", "Contoh: Iris", "Upload CSV"])

if sumber == "Contoh: Play Tennis":
    df, id_data = data_play_tennis(), "tennis"
elif sumber == "Contoh: Iris":
    df, id_data = data_iris(), "iris"
else:
    file = st.sidebar.file_uploader("Pilih file CSV", type=["csv"])
    if file is None:
        st.info("Silakan upload file CSV pada sidebar.")
        st.stop()
    try:
        df = baca_csv(file)
    except Exception as e:
        st.error(f"File tidak dapat dibaca: {e}")
        st.stop()
    id_data = f"{file.name}-{file.size}"

if df.shape[1] < 2 or len(df) < 4:
    st.error("Data minimal memiliki 2 kolom dan 4 baris.")
    st.stop()

# --- Sidebar: kolom dan model
st.sidebar.header("2. Kolom")
target = st.sidebar.selectbox("Kolom target (kelas)", df.columns,
                              index=len(df.columns) - 1, key=f"target-{id_data}")
pilihan = [k for k in df.columns if k != target]
fitur = st.sidebar.multiselect("Kolom fitur", pilihan, default=pilihan,
                               key=f"fitur-{id_data}-{target}",
                               help="Jangan sertakan kolom ID atau nama.")

st.sidebar.header("3. Model")
jenis_list = ["Gaussian", "Categorical", "Multinomial", "Bernoulli"]
jenis = st.sidebar.selectbox(
    "Jenis Naive Bayes", jenis_list,
    index=1 if id_data == "tennis" else 0, key=f"jenis-{id_data}",
    help="Gaussian: data angka. Categorical: data kategori. "
         "Multinomial: data frekuensi/hitungan. Bernoulli: data biner.")
alpha, n_bins = 1.0, 5
if jenis != "Gaussian":
    alpha = st.sidebar.slider("Alpha (Laplace smoothing)", 0.01, 5.0, 1.0)
if jenis == "Categorical":
    n_bins = st.sidebar.slider("Jumlah kelompok untuk data angka", 2, 10, 5)
test_size = st.sidebar.slider("Persentase data uji (%)", 10, 50, 30, 5) / 100
seed = st.sidebar.number_input("Random state", 0, 9999, 42)

# --- Persiapan data
data = df.dropna(subset=[target])
fitur = [k for k in fitur if data[k].notna().any()]
if not fitur:
    st.warning("Pilih minimal satu kolom fitur yang berisi data.")
    st.stop()

X = data[fitur].copy()
y = data[target].astype(str)
kolom_num = [k for k in fitur if pd.api.types.is_numeric_dtype(X[k])
             and not pd.api.types.is_bool_dtype(X[k])]
kolom_kat = [k for k in fitur if k not in kolom_num]
if kolom_num:
    X[kolom_num] = X[kolom_num].replace([np.inf, -np.inf], np.nan)
for k in kolom_kat:
    X[k] = X[k].astype("object").fillna("(kosong)").astype(str)

n_kelas = y.nunique()
if n_kelas < 2 or n_kelas > 50:
    st.error(f"Kolom target memiliki {n_kelas} kelas. Pilih kolom dengan 2-50 kelas.")
    st.stop()

# --- Pembagian data dan pelatihan
n_uji = int(np.ceil(len(y) * test_size))
bisa_stratify = (y.value_counts().min() >= 2 and n_uji >= n_kelas
                 and len(y) - n_uji >= n_kelas)
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=test_size, random_state=int(seed),
    stratify=y if bisa_stratify else None)

try:
    model = buat_model(jenis, X, kolom_num, kolom_kat, alpha, n_bins)
    model.fit(X_latih, y_latih)
    y_pred = model.predict(X_uji)
except Exception as e:
    st.error(f"Model gagal dilatih: {e}")
    st.stop()

tab_data, tab_eval, tab_pred = st.tabs(["📁 Data", "📈 Evaluasi", "🔮 Prediksi"])

with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah data", len(data))
    c2.metric("Jumlah fitur", len(fitur))
    c3.metric("Jumlah kelas", n_kelas)
    st.dataframe(data)
    st.subheader("Distribusi kelas")
    st.bar_chart(y.value_counts())

with tab_eval:
    c1, c2, c3 = st.columns(3)
    c1.metric("Akurasi data uji", f"{accuracy_score(y_uji, y_pred):.2%}")
    c2.metric("Data latih", len(y_latih))
    c3.metric("Data uji", len(y_uji))
    if len(data) < 50:
        st.warning("Data sangat sedikit, sehingga nilai akurasi kurang dapat diandalkan.")

    label = sorted(y.unique())
    st.subheader("Confusion matrix")
    st.dataframe(pd.DataFrame(
        confusion_matrix(y_uji, y_pred, labels=label),
        index=[f"Aktual: {v}" for v in label],
        columns=[f"Prediksi: {v}" for v in label]))

    st.subheader("Precision, recall, dan F1-score")
    laporan = classification_report(y_uji, y_pred, output_dict=True,
                                    zero_division=0)
    laporan.pop("accuracy", None)
    st.dataframe(pd.DataFrame(laporan).T.round(3))

    st.subheader("Hasil prediksi data uji")
    hasil = X_uji.copy()
    hasil["Aktual"] = y_uji
    hasil["Prediksi"] = y_pred
    st.dataframe(hasil)
    st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False),
                       "hasil_prediksi.csv", "text/csv")

with tab_pred:
    st.subheader("Masukkan data baru")
    masukan = {}
    kolom_ui = st.columns(2)
    for i, k in enumerate(fitur):
        with kolom_ui[i % 2]:
            if k in kolom_num:
                masukan[k] = st.number_input(
                    str(k), value=float(X[k].median()), key=f"in-{id_data}-{k}")
            else:
                masukan[k] = st.selectbox(
                    str(k), sorted(X[k].unique()), key=f"in-{id_data}-{k}")

    if st.button("Prediksi", type="primary"):
        baru = pd.DataFrame([masukan])
        st.success(f"Hasil prediksi **{target}**: **{model.predict(baru)[0]}**")
        proba = pd.DataFrame({"Kelas": model.classes_,
                              "Probabilitas": model.predict_proba(baru)[0]})
        st.dataframe(proba, hide_index=True)
        st.bar_chart(proba.set_index("Kelas"))
    st.caption("Model prediksi dilatih menggunakan data latih.")
