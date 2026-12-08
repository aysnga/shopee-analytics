import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import re
import os
import html

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


# =====================================================
# 1. KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="Shopee Sentiment Analytic",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ORANGE = "#EE4D2D"
GREEN = "#27AE60"
RED = "#E05252"
BLUE = "#4385D1"
PURPLE = "#9566C5"
DARK = "#212121"
MUTED = "#626B75"
BG = "#F4F6F9"

SENTIMENT_COLORS = {
    "Positif": GREEN,
    "Negatif": RED
}


# =====================================================
# 2. DESAIN CSS
# =====================================================

st.markdown("""
<style>
:root {
    --orange: #EE4D2D;
    --orange-light: #FFF1ED;
    --dark: #252525;
    --text: #333333;
    --muted: #555555;
    --background: #F4F6F9;
    --white: #FFFFFF;
}

.stApp {
    background-color: var(--background);
    color: var(--text);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp small,
.stApp div {
    color: var(--text);
}

h1, h2, h3, h4, h5, h6 {
    color: var(--dark) !important;
}

.stCaption,
[data-testid="stCaptionContainer"] p,
.stat-label,
.stat-description,
.panel-description {
    color: var(--muted) !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E8EAF0;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] b,
[data-testid="stSidebar"] strong {
    color: #333333 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #252525 !important;
}

[data-testid="stSidebar"] .stRadio > div {
    gap: 8px;
}

[data-testid="stSidebar"] .stRadio label {
    background-color: #FFFFFF;
    border-radius: 9px;
    padding: 10px 12px;
    transition: 0.2s;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background-color: #FFF0EC;
}

/* HEADER */
.hero {
    background: linear-gradient(120deg, #EE4D2D, #F87555);
    padding: 30px 34px;
    border-radius: 18px;
    margin-bottom: 25px;
    box-shadow: 0 5px 18px rgba(238,77,45,0.12);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 29px;
    margin-bottom: 8px;
}

.hero p {
    color: #FFFFFF !important;
    font-size: 14px;
    margin-bottom: 0;
}

/* KARTU STATISTIK */
.stat-card {
    background: #FFFFFF;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #EAECF0;
    min-height: 135px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.025);
}

.stat-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.stat-label {
    color: #555555 !important;
    font-size: 13px;
    font-weight: 500;
}

.stat-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 18px;
}

.stat-value {
    font-size: 29px;
    font-weight: 750;
    color: #252525 !important;
    margin-top: 13px;
}

.stat-description {
    font-size: 11px;
    color: #555555 !important;
    margin-top: 4px;
}

/* PANEL */
.panel {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #EAECF0;
    box-shadow: 0 3px 12px rgba(0,0,0,0.025);
    margin-bottom: 18px;
}

.panel-title {
    font-size: 17px;
    font-weight: 700;
    color: #252525 !important;
    margin-bottom: 5px;
}

.panel-description {
    color: #555555 !important;
    font-size: 12px;
}

/* TOMBOL */
.stButton > button {
    background: #EE4D2D !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px;
    padding: 10px 18px;
    font-weight: 600;
}

.stButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background: #D94324 !important;
    color: #FFFFFF !important;
}

/* INPUT */
.stTextArea textarea,
.stTextInput input {
    background: #FFFFFF !important;
    color: #252525 !important;
    border: 1px solid #D9DDE3 !important;
    border-radius: 9px !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #777777 !important;
    opacity: 1;
}

/* TABEL */
[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border: 1px solid #EAECF0;
    border-radius: 10px;
}

[data-testid="stDataFrame"] * {
    color: #333333 !important;
}

/* INFORMASI */
[data-testid="stAlert"] {
    background-color: #FFF1ED !important;
    border: 1px solid #FFD1C5 !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #D3D3D3 !important;
}

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 10px;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #333333 !important;
}

/* HASIL KLASIFIKASI */
.prediction-card {
    background: #FFFFFF;
    border: 2px solid #EE4D2D;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}

/* FOOTER */
.footer {
    text-align: center;
    padding: 20px;
    margin-top: 25px;
    border-top: 1px solid #E5E7EB;
}

.footer h4 {
    color: #EE4D2D !important;
    font-size: 16px;
}

.footer p {
    color: #555555 !important;
    font-size: 12px;
}

hr {
    border-color: #E8EAF0;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMUAT MODEL DAN DATASET
# =====================================================

@st.cache_resource
def load_model():
    model = joblib.load("model_nb.pkl")
    tfidf = joblib.load("tfidf.pkl")
    return model, tfidf


@st.cache_data
def load_dataset():
    data = pd.read_csv("ulasan_shopee_bersih.csv")

    # Memastikan kolom label tersedia
    if "label" not in data.columns:
        raise ValueError("Kolom label tidak ditemukan dalam dataset.")

    # Membersihkan spasi dan menyamakan penulisan label
    data["label"] = (
        data["label"]
        .astype("string")
        .str.strip()
        .str.capitalize()
    )

    # Menghapus baris yang labelnya kosong
    data = data.dropna(subset=["label"])

    return data


# ==========================================
# PROSES PEMUATAN MODEL DAN DATASET
# ==========================================

try:
    model, tfidf = load_model()
    data = load_dataset()

except Exception as e:
    st.error(f"Gagal memuat model atau dataset: {e}")
    st.stop()


# ==========================================
# VALIDASI LABEL DATASET
# ==========================================

label_valid = {"Positif", "Negatif"}

label_dataset = set(data["label"].unique())

if not label_dataset.issubset(label_valid) or not label_dataset:
    st.error(
        "Label dataset tidak sesuai. "
        "Label yang diperbolehkan adalah Positif dan Negatif."
    )

    st.write("Label yang ditemukan:", sorted(label_dataset))
    st.stop()

# Menampilkan informasi dataset
st.success("Model Naive Bayes dan dataset berhasil dimuat.")

st.write("Jumlah data:", len(data))
st.write("Distribusi label:")
st.write(data["label"].value_counts())

# =====================================================
# 4. PREPROCESSING
# =====================================================

factory_stemmer = StemmerFactory()
stemmer = factory_stemmer.create_stemmer()

factory_stopword = StopWordRemoverFactory()
stopwords = set(factory_stopword.get_stop_words())

kata_penting = {
    "tidak", "bukan", "belum",
    "jangan", "kurang", "tanpa"
}

stopwords = stopwords - kata_penting


# Normalisasi kata sesuai preprocessing training

normalisasi = {
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "tdk": "tidak",
    "ndak": "tidak",

    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "bgt": "banget",
    "aja": "saja",
    "krn": "karena",
    "tp": "tapi",
    "udah": "sudah",
    "blm": "belum",
    "dr": "dari",
    "klo": "kalau",
    "kl": "kalau",
    "pdhl": "padahal",
    "sm": "sama",
    "sy": "saya",
    "gw": "saya",
    "aku": "aku",
    "nya": "nya",

    "blom": "belum",
    "gajelas": "tidak jelas",
    "gakjelas": "tidak jelas",
    "bener": "benar",
    "bangettt": "banget",
    "lemot": "lambat",
    "lama²": "lama",
    "apk": "aplikasi",
    "aplikasinya": "aplikasinya",
    "mantul": "mantap",
    "makasih": "terima kasih",
    "thx": "terima kasih",
    "thanks": "terima kasih",
    "ok": "baik",
    "oke": "baik",
    "okay": "baik"
}


def cleaning(teks):
    teks = str(teks)
    teks = teks.lower()
    teks = re.sub(r"http\S+|www\S+", "", teks)
    teks = re.sub(r"@\w+|#\w+", "", teks)
    teks = re.sub(r"[^a-zA-Z\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks)
    return teks.strip()


def case_folding(teks):
    return teks.lower()


def normalisasi_kata(teks):
    tokens = teks.split()
    hasil = []

    for kata in tokens:
        hasil.extend(normalisasi.get(kata, kata).split())

    return " ".join(hasil)


def tokenizing(teks):
    return teks.split()


def stopword_removal(tokens):
    return [
        kata for kata in tokens
        if kata not in stopwords
    ]


def stemming(tokens):
    teks = " ".join(tokens)
    return stemmer.stem(teks)


def preprocessing(teks):
    teks = cleaning(teks)
    teks = case_folding(teks)
    teks = normalisasi_kata(teks)
    tokens = tokenizing(teks)
    tokens = stopword_removal(tokens)
    hasil = stemming(tokens)
    return hasil


# =====================================================
# 5. DATA STATISTIK
# =====================================================

kategori = ["Positif", "Negatif"]

distribusi = (
    data["label"]
    .value_counts()
    .reindex(kategori, fill_value=0)
)

total_data = len(data)

jumlah_positif = int(distribusi["Positif"])
jumlah_negatif = int(distribusi["Negatif"])


# =====================================================
# 6. FUNGSI KARTU STATISTIK
# =====================================================

def stat_card(judul, angka, keterangan, ikon, warna, bg):
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-top">
            <span class="stat-label">{judul}</span>
            <div class="stat-icon"
                 style="background:{bg}; color:{warna};">
                {ikon}
            </div>
        </div>
        <div class="stat-value">{angka}</div>
        <div class="stat-description">{keterangan}</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 7. FUNGSI HEADER
# =====================================================

def page_header(judul, deskripsi):
    st.markdown(f"""
    <div class="hero">
        <h1>{judul}</h1>
        <p>{deskripsi}</p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 8. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:8px 0 18px 0;">
        <div style="font-size:25px; font-weight:800;
                    color:#EE4D2D;">
            🛍️ SHOPEE
        </div>
        <div style="font-size:12px; color:#626B75;
                    letter-spacing:1px;">
            SENTIMENT ANALYTIC
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**MENU UTAMA**")

    menu = st.radio(
        "Navigasi",
        [
            "📊 Dashboard",
            "📁 Informasi Dataset",
            "📈 Evaluasi Model",
            "🔍 Klasifikasi Ulasan",
            "ℹ️ Tentang Aplikasi"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### Informasi Model")

    st.success("Model berhasil dimuat")

    st.markdown("""
    <div style="font-size:13px; line-height:2;">
        <b>Algoritma</b><br>
        Multinomial Naive Bayes<br>
        <b>Ekstraksi Fitur</b><br>
        TF-IDF<br>
        <b>Penanganan Data</b><br>
        Random Oversampling
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Shopee Sentiment Analytic")
    st.caption("© 2026")


# =====================================================
# 9. DASHBOARD
# =====================================================

if menu == "📊 Dashboard":

    page_header(
        "Shopee Sentiment Analytic",
        "Dashboard analisis sentimen ulasan pengguna aplikasi Shopee."
    )

    st.markdown("### Sales & Sentiment Overview")
    st.caption("Ringkasan data ulasan yang digunakan dalam penelitian.")

    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        stat_card(
            "Total Ulasan",
            f"{total_data:,}",
            "Seluruh data yang digunakan",
            "▤",
            BLUE,
            "#EAF2FF"
        )

    with c2:
        stat_card(
            "Ulasan Positif",
            f"{jumlah_positif:,}",
            "Kategori sentimen positif",
            "☺",
            GREEN,
            "#E8F7EF"
        )

    with c3:
        stat_card(
            "Ulasan Negatif",
            f"{jumlah_negatif:,}",
            "Kategori sentimen negatif",
            "☹",
            RED,
            "#FDECEC"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    kiri, kanan = st.columns([1.35, 1], gap="large")

    with kiri:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">Distribusi Sentimen</div>
            <div class="panel-description">
                Jumlah ulasan berdasarkan kategori sentimen
            </div>
        </div>
        """, unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(8, 4))

        bars = ax.bar(
            distribusi.index,
            distribusi.values,
            color=[GREEN, RED],
            width=0.55
        )

        ax.set_ylabel("Jumlah Ulasan", color=DARK)
        ax.set_facecolor("#FFFFFF")
        fig.patch.set_facecolor("#FFFFFF")

        ax.tick_params(axis="both", colors=MUTED)
        ax.grid(axis="y", linestyle="--", alpha=0.2)
        ax.set_axisbelow(True)

        for bar in bars:
            tinggi = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                tinggi + 5,
                f"{int(tinggi)}",
                ha="center",
                color=DARK,
                fontweight="bold"
            )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#E5E7EB")
        ax.spines["bottom"].set_color("#E5E7EB")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with kanan:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">Persentase Sentimen</div>
            <div class="panel-description">
                Perbandingan persentase setiap kategori
            </div>
        </div>
        """, unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.pie(
            distribusi.values,
            labels=distribusi.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=[GREEN, RED],
            textprops={
                "color": DARK,
                "fontsize": 10
            },
            wedgeprops={
                "width": 0.38,
                "edgecolor": "white",
                "linewidth": 3
            }
        )

        fig.patch.set_facecolor("#FFFFFF")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Model Performance")

    m1, m2, m3 = st.columns(3)

    with m1:
        stat_card(
            "Accuracy",
            "80,25%",
            "Ketepatan prediksi model",
            "✓",
            GREEN,
            "#E8F7EF"
        )

    with m2:
        stat_card(
            "Macro Recall",
            "0,82",
            "Rata-rata kemampuan mengenali kelas",
            "↗",
            BLUE,
            "#EAF2FF"
        )

    with m3:
        stat_card(
            "Macro F1-Score",
            "0,80",
            "Keseimbangan precision dan recall",
            "◎",
            PURPLE,
            "#F2EAFE"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class="panel">
        <div class="panel-title">Tentang Analisis</div>
        <p style="color:#626B75; font-size:13px;">
        Aplikasi ini digunakan untuk mengklasifikasikan ulasan
        pengguna Shopee menjadi dua kategori, yaitu Positif
        dan Negatif. Proses klasifikasi menggunakan
        pembobotan TF-IDF dan algoritma Multinomial Naive Bayes.
        Random Oversampling digunakan pada data training
        untuk membantu menangani ketidakseimbangan kelas.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 10. INFORMASI DATASET
# =====================================================

elif menu == "📁 Informasi Dataset":

    page_header(
        "Informasi Dataset",
        "Lihat jumlah, distribusi, dan isi data ulasan Shopee."
    )

    a, b, c = st.columns(3)

    with a:
        stat_card(
            "Total Data",
            f"{len(data):,}",
            "Jumlah data ulasan",
            "▤",
            BLUE,
            "#EAF2FF"
        )

    with b:
        stat_card(
            "Jumlah Kolom",
            f"{len(data.columns)}",
            "Atribut dalam dataset",
            "▦",
            PURPLE,
            "#F2EAFE"
        )

    with c:
        stat_card(
            "Data Kosong",
            f"{int(data.isnull().sum().sum())}",
            "Nilai kosong pada dataset",
            "○",
            RED,
            "#FDECEC"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    kiri, kanan = st.columns([1, 1.3], gap="large")

    with kiri:

        st.markdown("### Distribusi Kategori")

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.barh(
            distribusi.index,
            distribusi.values,
            color=[GREEN, RED],
            height=0.55
        )

        ax.set_xlabel("Jumlah Ulasan")
        ax.set_facecolor("#FFFFFF")
        fig.patch.set_facecolor("#FFFFFF")
        ax.tick_params(colors=MUTED)
        ax.grid(axis="x", alpha=0.2, linestyle="--")
        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with kanan:

        st.markdown("### Informasi Kolom")

        informasi = pd.DataFrame({
            "Nama Kolom": data.columns,
            "Jumlah Data Terisi": [
                data[col].notna().sum()
                for col in data.columns
            ],
            "Tipe Data": [
                str(data[col].dtype)
                for col in data.columns
            ]
        })

        st.dataframe(
            informasi,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")
    st.markdown("### Data Ulasan")

    if "ulasan" in data.columns:

        cari = st.text_input(
            "Cari ulasan",
            placeholder="Ketik kata yang ingin dicari..."
        )

        hasil = data.copy()

        if cari:
            hasil = hasil[
                hasil["ulasan"].astype(str).str.contains(
                    cari,
                    case=False,
                    na=False
                )
            ]

        st.dataframe(
            hasil,
            use_container_width=True,
            height=420
        )

        st.caption(f"Jumlah data ditampilkan: {len(hasil)}")

    else:
        st.warning("Kolom ulasan tidak ditemukan.")


# =====================================================
# 11. EVALUASI MODEL
# =====================================================

elif menu == "📈 Evaluasi Model":

    page_header(
        "Evaluasi Model",
        "Hasil pengujian algoritma Multinomial Naive Bayes."
    )

    st.markdown("### Ringkasan Performa")

    a, b, c, d = st.columns(4)

    with a:
        stat_card(
            "Accuracy",
            "80,25%",
            "Ketepatan keseluruhan",
            "✓",
            GREEN,
            "#E8F7EF"
        )

    with b:
        stat_card(
            "Precision",
            "0,81",
            "Macro average",
            "◎",
            BLUE,
            "#EAF2FF"
        )

    with c:
        stat_card(
            "Recall",
            "0,82",
            "Macro average",
            "↗",
            BLUE,
            "#EAF2FF"
        )

    with d:
        stat_card(
            "F1-Score",
            "0,80",
            "Macro average",
            "◈",
            PURPLE,
            "#F2EAFE"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    kiri, kanan = st.columns([1.1, 1], gap="large")

    with kiri:

        st.markdown("### Confusion Matrix")

        if os.path.exists("hasil/confusion_matrix.png"):

            st.image(
                "hasil/confusion_matrix.png",
                use_container_width=True
            )

        else:
            st.warning("File confusion matrix belum ditemukan.")

    with kanan:

        st.markdown("### Classification Report")

        evaluasi = pd.DataFrame({
            "Kategori": ["Positif", "Negatif"],
            "Precision": [0.92, 0.70],
            "Recall": [0.73, 0.91],
            "F1-Score": [0.81, 0.79],
            "Support": [92, 65]
        })

        st.dataframe(
            evaluasi,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.info(
        "Model memperoleh akurasi sebesar 80,25% pada 157 data "
        "pengujian. Recall kategori Negatif sebesar 0,91, "
        "sedangkan recall kategori Positif sebesar 0,73."
    )


# =====================================================
# 12. KLASIFIKASI ULASAN
# =====================================================

elif menu == "🔍 Klasifikasi Ulasan":

    page_header(
        "Klasifikasi Ulasan",
        "Masukkan ulasan untuk mengetahui kategori sentimennya."
    )

    kiri, kanan = st.columns([1.2, 0.8], gap="large")

    with kiri:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">Masukkan Ulasan</div>
            <div class="panel-description">
                Tuliskan ulasan pengguna Shopee yang ingin dianalisis.
            </div>
        </div>
        """, unsafe_allow_html=True)

        ulasan = st.text_area(
            "Teks ulasan",
            placeholder=(
                "Contoh: Barang bagus, pengiriman cepat "
                "dan pelayanan sangat memuaskan..."
            ),
            height=180,
            label_visibility="collapsed"
        )

        proses = st.button(
            "🔍 Analisis Sentimen",
            use_container_width=True
        )

    with kanan:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">Informasi Klasifikasi</div>
            <p style="font-size:13px; color:#626B75;">
                Sistem menggunakan algoritma Multinomial Naive Bayes
                untuk menentukan kategori sentimen berdasarkan
                teks ulasan yang dimasukkan.
            </p>
            <hr>
            <p style="font-size:13px;"><b>😊 Positif</b><br>
                Ulasan dengan sentimen positif.
            </p>
            <p style="font-size:13px;"><b>☹️ Negatif</b><br>
                Ulasan dengan sentimen negatif.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # PROSES KLASIFIKASI
    if proses:

        if not ulasan.strip():

            st.warning("Silakan masukkan ulasan terlebih dahulu.")

        else:

            try:

                # Preprocessing teks ulasan
                teks_bersih = preprocessing(ulasan)

                if not teks_bersih.strip():

                    st.warning(
                        "Teks ulasan tidak memiliki kata yang "
                        "dapat diproses."
                    )

                else:

                    # Mengubah teks menjadi TF-IDF
                    teks_tfidf = tfidf.transform([teks_bersih])

                    # Melakukan prediksi sentimen
                    prediksi = model.predict(teks_tfidf)[0]

                    # Mengambil probabilitas prediksi
                    probabilitas = model.predict_proba(
                        teks_tfidf
                    )[0]

                    # Menentukan warna dan ikon hasil
                    warna_hasil = SENTIMENT_COLORS.get(
                        prediksi, ORANGE
                    )

                    ikon_hasil = {
                        "Positif": "😊",
                        "Negatif": "☹️"
                    }.get(prediksi, "🔍")

                    # Menampilkan hasil klasifikasi
                    st.markdown("---")
                    st.markdown("### Hasil Analisis")

                    st.markdown(f"""
                    <div class="prediction-card">
                        <div style="font-size:40px;">
                            {ikon_hasil}
                        </div>
                        <div style="font-size:13px;
                                    color:#626B75;">
                            KATEGORI SENTIMEN
                        </div>
                        <div style="font-size:30px;
                                    font-weight:800;
                                    color:{warna_hasil};">
                            {prediksi.upper()}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    # Membagi tampilan informasi hasil
                    kiri, kanan = st.columns([1, 1])

                    with kiri:

                        st.markdown("### Probabilitas Prediksi")

                        hasil_prob = pd.DataFrame({
                            "Kategori": model.classes_,
                            "Probabilitas": probabilitas
                        })

                        for _, baris in hasil_prob.iterrows():

                            nama = baris["Kategori"]
                            nilai = float(baris["Probabilitas"])

                            st.write(f"**{nama}**")
                            st.progress(nilai)
                            st.caption(
                                f"{nilai * 100:.2f}%"
                            )

                    with kanan:

                        st.markdown(
                            "### Teks Hasil Preprocessing"
                        )

                        teks_tampil = html.escape(teks_bersih)

                        st.markdown(
                            f"""
                            <div class="panel">
                                <p style="font-size:13px;
                                          color:#626B75;">
                                    {teks_tampil}
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    # Menampilkan ulasan asli
                    with st.expander("Lihat ulasan asli"):
                        st.write(ulasan)

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat klasifikasi: {e}"
                )
# =====================================================
# 13. TENTANG APLIKASI
# =====================================================

elif menu == "ℹ️ Tentang Aplikasi":

    page_header(
        "Tentang Aplikasi",
        "Informasi mengenai Shopee Sentiment Analytic."
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">
            Shopee Sentiment Analytic
        </div>
        <p style="font-size:14px; color:#626B75;">
        Shopee Sentiment Analytic merupakan aplikasi yang
        digunakan untuk mengklasifikasikan ulasan pengguna
        aplikasi Shopee berdasarkan tingkat kepuasan.
        </p>
        <p style="font-size:14px; color:#626B75;">
        Klasifikasi dilakukan ke dalam dua kategori,
        yaitu Positif dan Negatif.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Metode yang Digunakan")

    metode1, metode2 = st.columns(2)

    with metode1:

        st.markdown("""
        <div class="panel">
            <div style="font-size:25px;">📝</div>
            <div class="panel-title">TF-IDF</div>
            <p style="font-size:13px; color:#626B75;">
            Digunakan untuk mengubah teks ulasan menjadi
            representasi angka berdasarkan bobot kata.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with metode2:

        st.markdown("""
        <div class="panel">
            <div style="font-size:25px;">🤖</div>
            <div class="panel-title">Multinomial Naive Bayes</div>
            <p style="font-size:13px; color:#626B75;">
            Digunakan untuk memprediksi kategori sentimen
            dari setiap ulasan pengguna.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="panel">
        <div class="panel-title">Tahapan Pengolahan Data</div>
        <p style="font-size:13px; color:#626B75;">
        1. Cleaning<br>
        2. Case Folding<br>
        3. Normalisasi Kata<br>
        4. Tokenizing<br>
        5. Stopword Removal<br>
        6. Stemming<br>
        7. TF-IDF<br>
        8. Random Oversampling pada data training<br>
        9. Klasifikasi menggunakan Multinomial Naive Bayes
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 14. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <h4>SHOPEE SENTIMENT ANALYTIC</h4>
    <p>Sentiment Analysis Dashboard</p>
    <p>Developed using Streamlit and Machine Learning</p>
</div>
""", unsafe_allow_html=True)
