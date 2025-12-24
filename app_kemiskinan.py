import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from wordcloud import WordCloud, STOPWORDS

# ==========================================
# KONFIGURASI HALAMAN STREAMLIT
# ==========================================
st.set_page_config(page_title="Analisis Kemiskinan", layout="wide")
st.title("Aplikasi Analisis & Klasifikasi Data Kemiskinan")

# Mengatur style plot
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_style("whitegrid")

# ==========================================
# SIDEBAR: UPLOAD DATA
# ==========================================
st.sidebar.header("Panel Kontrol")
uploaded_file = st.sidebar.file_uploader("Upload File CSV (Data Kemiskinan)", type=["csv"])

if uploaded_file is not None:
    # --- 1. MEMUAT DATA ---
    st.header("1. Data Overview")
    df = pd.read_csv(uploaded_file)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Info Data Awal")
        st.dataframe(df.head())
    
    with col2:
        st.subheader("Statistik Deskriptif")
        st.write(df.describe())

    # --- 2. PREPROSES DATA ---
    st.header("2. Preprocessing Data")
    
    # Cleaning kolom numerik
    kolom_numerik_all = [
        'Jumlah Penduduk Miskin (000)', 'Persentase Penduduk Miskin',
        'P1\u200b', 'P2\u200b', 'Garis Kemiskinan (Rp/Kap/Bulan)',
        '< SD', 'Tamat SD/SMP', '>= SMA', '7-12 Tahun', '13-15 Tahun',
        'Tidak Bekerja *)', 'Bekerja di Sektor Informal', 'Bekerja di Sektor Formal',
        'Bekerja di Sektor Pertanian', 'Bekerja Bukan di Sektor Pertanian',
        'Miskin', 'Tidak Miskin', 'Miskin dan Tidak Miskin',
        'Air Layak', 'Jamban Sendiri / Bersama'
    ]

    for col in kolom_numerik_all:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(r'[^\d,\.]', '', regex=True)
            df[col] = df[col].astype(str).str.replace('.', '', regex=False)
            df[col] = df[col].astype(str).str.replace(',', '.', regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Imputasi Missing Value
    missing_before = df.isnull().sum().sum()
    df.fillna(df.median(numeric_only=True), inplace=True)
    st.success(f"Imputasi Median Selesai. Missing Value: {missing_before} -> {df.isnull().sum().sum()}")

    # Penanganan Outlier
    feature_outlier = 'Persentase Penduduk Miskin'
    if feature_outlier in df.columns:
        Q1 = df[feature_outlier].quantile(0.25)
        Q3 = df[feature_outlier].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        df[feature_outlier] = np.where(df[feature_outlier] > upper_bound, upper_bound, df[feature_outlier])
        df[feature_outlier] = np.where(df[feature_outlier] < lower_bound, lower_bound, df[feature_outlier])
        st.info(f"Outlier Capping selesai untuk fitur: {feature_outlier}")

    # --- 3. DISKRITISASI TARGET ---
    target_col = 'P2\u200b'
    if target_col in df.columns:
        Q1_p2 = df[target_col].quantile(0.33)
        Q2_p2 = df[target_col].quantile(0.66)

        def categorize_p2(p2_value):
            if p2_value <= Q1_p2: return 'Rendah'
            elif p2_value <= Q2_p2: return 'Sedang'
            else: return 'Tinggi'

        df['P2_Kategori'] = df[target_col].apply(categorize_p2)
        st.write("Distribusi Kelas Target (P2_Kategori):")
        st.bar_chart(df['P2_Kategori'].value_counts())

    # --- 4. EDA & WORDCLOUD ---
    st.header("3. Exploratory Data Analysis (EDA)")

    # Word Cloud
    if st.checkbox("Tampilkan Word Cloud"):
        st.subheader("Word Cloud per Kategori")
        p2_categories = ['Rendah', 'Sedang', 'Tinggi']
        stopwords_custom = set(STOPWORDS)
        stopwords_custom.update(['kabupaten', 'kota', 'dan', 'di', 'pada', 'yang', 'dari', 'prop', 'prov'])
        
        cols_wc = st.columns(3)
        for idx, category in enumerate(p2_categories):
            df_filtered = df[df['P2_Kategori'] == category]
            text = " ".join(df_filtered['Kabupaten/Kota'].astype(str).tolist())
            
            if text:
                wordcloud = WordCloud(width=400, height=300, background_color='white', colormap='viridis', stopwords=stopwords_custom, max_words=50).generate(text)
                with cols_wc[idx]:
                    st.image(wordcloud.to_array(), caption=f"Kategori: {category}")

    # Visualisasi Grafik
    tab1, tab2, tab3, tab4 = st.tabs(["Violin P1 vs P2", "Heatmap Korelasi", "Pendidikan vs P2", "Sektor Informal vs P2"])

    with tab1:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.violinplot(x='P2_Kategori', y='P1\u200b', data=df, order=['Rendah', 'Sedang', 'Tinggi'], palette='coolwarm', ax=ax)
        st.pyplot(fig)

    with tab2:
        le = LabelEncoder()
        df['P2_Encoded'] = le.fit_transform(df['P2_Kategori'])
        corr_cols = ['P2_Encoded', 'P1\u200b', 'Persentase Penduduk Miskin', 'Garis Kemiskinan (Rp/Kap/Bulan)', '< SD', 'Tidak Bekerja *)', 'Bekerja di Sektor Informal', 'Air Layak']
        # Filter kolom yang benar-benar ada
        valid_corr_cols = [c for c in corr_cols if c in df.columns]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df[valid_corr_cols].corr(), annot=True, fmt=".2f", cmap='coolwarm', linewidths=.5, ax=ax)
        st.pyplot(fig)

    with tab3:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.violinplot(x='P2_Kategori', y='< SD', data=df, order=['Rendah', 'Sedang', 'Tinggi'], palette='Set1', ax=ax)
        st.pyplot(fig)

    with tab4:
        # Ini grafik sektor informal yang kamu tanyakan sebelumnya
        if 'Bekerja di Sektor Informal' in df.columns:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.violinplot(x='P2_Kategori', y='Bekerja di Sektor Informal', data=df, order=['Rendah', 'Sedang', 'Tinggi'], palette='plasma', ax=ax)
            st.pyplot(fig)
        else:
            st.warning("Kolom 'Bekerja di Sektor Informal' tidak ditemukan.")

    # --- 5. MODELING ---
    st.header("4. Klasifikasi & Evaluasi Model")
    
    fitur_final = ['P1\u200b', 'Persentase Penduduk Miskin', 'Garis Kemiskinan (Rp/Kap/Bulan)', '< SD', 'Air Layak']
    # Pastikan fitur ada
    fitur_use = [f for f in fitur_final if f in df.columns]

    if st.button("Jalankan Training Model"):
        X = df[fitur_use]
        y = df['P2_Kategori']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        results = {}

        def run_model(model, name, scaled=False):
            X_tr = X_train_scaled if scaled else X_train
            X_ts = X_test_scaled if scaled else X_test
            model.fit(X_tr, y_train)
            y_pred = model.predict(X_ts)
            acc = accuracy_score(y_test, y_pred)
            return acc, classification_report(y_test, y_pred, output_dict=True)

        # Skenario Model (Disederhanakan untuk demo)
        models = {
            "DT (Max Depth 3)": DecisionTreeClassifier(max_depth=3, random_state=42),
            "RF (Default)": RandomForestClassifier(random_state=42),
            "LR (C=0.1)": LogisticRegression(random_state=42, C=0.1, max_iter=200)
        }

        col_res = st.columns(len(models))
        
        best_model_name = ""
        best_acc = 0

        for idx, (name, model) in enumerate(models.items()):
            is_scaled = "LR" in name
            acc, report = run_model(model, name, scaled=is_scaled)
            results[name] = acc
            
            if acc > best_acc:
                best_acc = acc
                best_model_name = name

            with col_res[idx]:
                st.metric(label=name, value=f"{acc:.2%}")
                st.json(report['macro avg']) # Tampilkan detail sederhana

        st.success(f"Model Terbaik: **{best_model_name}** dengan Akurasi **{best_acc:.2%}**")

else:
    st.warning("Silakan upload file CSV 'Data Kemiskinan Kabupaten_Kota.csv' pada panel di sebelah kiri untuk memulai.")