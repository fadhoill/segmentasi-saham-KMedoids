import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

FEATURE_COLS = [
    "ROE",
    "NPM",
    "PER",
    "PBV",
    "Annual Return (%)",
    "Volatility (%)",
    "Max Drawdown (%)",
]

PREPROCESSING_SPEC = [
    {
        "Variabel": "ROE",
        "Kolom": "ROE",
        "Transformasi": "None",
        "Scaling": "RobustScaler",
        "Alasan": "Skala persentase relatif moderat; cukup distandarisasi dengan median & IQR tanpa distorsi outlier UNVR (170.75%).",
    },
    {
        "Variabel": "NPM",
        "Kolom": "NPM",
        "Transformasi": "Signed Log",
        "Scaling": "RobustScaler",
        "Alasan": "Memuat nilai negatif (rugi bersih) sekaligus ekstrem (hingga -1744.3%); Signed Log menjaga tanda sambil menekan skewness.",
    },
    {
        "Variabel": "PER",
        "Kolom": "PER",
        "Transformasi": "Signed Log",
        "Scaling": "RobustScaler",
        "Alasan": "Memuat PER negatif saat rugi dan positif ratusan kali; Signed Log menstabilkan rentang skala dua arah.",
    },
    {
        "Variabel": "PBV",
        "Kolom": "PBV",
        "Transformasi": "Log1p",
        "Scaling": "RobustScaler",
        "Alasan": "Seluruh nilai positif (> 0) namun sangat right-skewed oleh saham hyper-valuation (> 100x); Log1p merapatkan ekor kanan.",
    },
    {
        "Variabel": "Annual Return",
        "Kolom": "Annual Return (%)",
        "Transformasi": "None",
        "Scaling": "RobustScaler",
        "Alasan": "Mempertahankan skala linear imbal hasil sehingga lonjakan parabolik ekstrem (MORA) tetap teridentifikasi sebagai outlier klaster.",
    },
    {
        "Variabel": "Volatility",
        "Kolom": "Volatility (%)",
        "Transformasi": "None",
        "Scaling": "RobustScaler",
        "Alasan": "Sebaran sudah mendekati simetris (skewness rendah ~0.53); tidak memerlukan transformasi non-linear.",
    },
    {
        "Variabel": "Max Drawdown",
        "Kolom": "Max Drawdown (%)",
        "Transformasi": "None",
        "Scaling": "RobustScaler",
        "Alasan": "Rentang terbatas (-74.73% s.d. -9.68%) dengan sebaran cukup simetris; langsung diskalakan secara robust.",
    },
]


@st.cache_data
def load_data() -> pd.DataFrame:
    """Memuat dataset segmentasi saham BEI yang telah dilengkapi kolom sektor."""
    return pd.read_csv("data/idx_stocks_segmented_fix.csv")


def apply_transform(series: pd.Series, method: str) -> pd.Series:
    """Menerapkan transformasi numerik sesuai spesifikasi preprocessing."""
    if method == "Signed Log":
        return np.sign(series) * np.log1p(np.abs(series))
    if method == "Log1p":
        return np.log1p(series)
    return series.copy()


def robust_scale_frame(df_features: pd.DataFrame, reference_df: pd.DataFrame) -> pd.DataFrame:
    """Melakukan Robust Scaling berbasis median dan IQR dari data referensi."""
    medians = reference_df.median()
    iqr = (reference_df.quantile(0.75) - reference_df.quantile(0.25)).replace(0, 1.0)
    return (df_features - medians) / iqr


@st.cache_data
def build_preprocessed_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menghasilkan fitur hasil transformasi dan hasil RobustScaler pada dataset penuh."""
    transformed = pd.DataFrame(index=df.index)
    for spec in PREPROCESSING_SPEC:
        col = spec["Kolom"]
        transformed[col] = apply_transform(df[col], spec["Transformasi"])
    scaled = robust_scale_frame(transformed, transformed)
    return transformed, scaled


def compute_descriptive_stats(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Menghitung statistik deskriptif lengkap beserta skewness untuk fitur numerik."""
    stats = df[cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats = stats.rename(columns={"50%": "median"})
    stats["skewness"] = df[cols].skew()
    stats["count"] = stats["count"].astype(int)
    return stats.round(2)


# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="IDX Top Market-Cap Segmentation",
    page_icon="📈",
    layout="wide",
)

df = load_data()
transformed_full, scaled_full = build_preprocessed_data(df)

# 2. Header & KPI Ringkas
st.title("📊 Segmentasi Saham Top Market-Cap BEI (K-Medoids)")
st.markdown(
    "Pemetaan dua dimensi berbasis **Fundamental (`ROE, NPM, PER, PBV`)** dan "
    "**Price Behavior (`Annual Return, Volatility, Max Drawdown`)**."
)

# 3. Sidebar Filter
st.sidebar.header("🔍 Filter Eksplorasi")
selected_sectors = st.sidebar.multiselect(
    "Sektor:",
    options=sorted(df["Sector"].unique()),
    default=sorted(df["Sector"].unique()),
)
selected_fund = st.sidebar.multiselect(
    "Klaster Fundamental:",
    options=df["Fund_Cluster_Short"].unique(),
    default=df["Fund_Cluster_Short"].unique(),
)
selected_price = st.sidebar.multiselect(
    "Klaster Price Behavior:",
    options=df["Price_Cluster_Short"].unique(),
    default=df["Price_Cluster_Short"].unique(),
)

filtered_df = df[
    (df["Sector"].isin(selected_sectors))
    & (df["Fund_Cluster_Short"].isin(selected_fund))
    & (df["Price_Cluster_Short"].isin(selected_price))
]

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Emiten Terpilih", f"{len(filtered_df)} / {len(df)}")
kpi2.metric("Jumlah Sektor", f"{filtered_df['Sector'].nunique()} / {df['Sector'].nunique()}")
kpi3.metric("Dimensi Fitur", "7 Numerik (4 Fund, 3 Price)")
kpi4.metric("Missing Values", int(filtered_df.isna().sum().sum()))

if filtered_df.empty:
    st.warning("Tidak ada emiten yang cocok dengan kombinasi filter saat ini. Ubah pilihan di sidebar.")
    st.stop()

# 4. Tab Navigasi
tab_overview, tab_eda, tab_prep, tab_matrix, tab_risk, tab_medoid = st.tabs([
    "📋 Overview Data",
    "🔎 Visualisasi EDA",
    "⚙️ Preprocessing & Referensi",
    "🗺️ Matriks Silang & Screener",
    "📈 Risiko & Valuasi",
    "🏅 Profil Medoid & Klaster",
])

with tab_overview:
    st.subheader("Ringkasan Struktur Dataset")
    st.markdown(
        f"Dataset berisi **{len(df)} emiten berkapitalisasi pasar terbesar di BEI** yang tersebar pada "
        f"**{df['Sector'].nunique()} sektor** dengan **17 kolom**: identitas (`Ticker`, `Sector`), "
        "4 rasio **Fundamental** (`ROE`, `NPM`, `PER`, `PBV`), 3 metrik **Price Behavior** "
        "(`Annual Return (%)`, `Volatility (%)`, `Max Drawdown (%)`), serta label klaster dan penanda *medoid* K-Medoids."
    )

    col_sec, col_clu = st.columns(2)
    with col_sec:
        sector_counts = (
            filtered_df["Sector"]
            .value_counts()
            .reset_index()
            .rename(columns={"count": "Jumlah Emiten"})
            .sort_values("Jumlah Emiten", ascending=True)
        )
        fig_sector = px.bar(
            sector_counts,
            x="Jumlah Emiten",
            y="Sector",
            orientation="h",
            text="Jumlah Emiten",
            color="Jumlah Emiten",
            color_continuous_scale="Blues",
            title="Distribusi Emiten per Sektor",
        )
        fig_sector.update_layout(coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(fig_sector, width="stretch")

    with col_clu:
        cluster_dim = st.radio(
            "Lihat Komposisi Klaster:",
            options=["Fundamental", "Price Behavior"],
            horizontal=True,
        )
        cluster_col = "Fund_Cluster_Short" if cluster_dim == "Fundamental" else "Price_Cluster_Short"
        cluster_counts = (
            filtered_df[cluster_col]
            .value_counts()
            .reset_index()
            .rename(columns={"count": "Jumlah Emiten"})
        )
        fig_cluster_dist = px.pie(
            cluster_counts,
            names=cluster_col,
            values="Jumlah Emiten",
            hole=0.45,
            title=f"Proporsi Klaster {cluster_dim}",
        )
        st.plotly_chart(fig_cluster_dist, width="stretch")

    st.subheader("Statistik Deskriptif Fitur Numerik")
    desc_df = compute_descriptive_stats(filtered_df, FEATURE_COLS)
    st.dataframe(desc_df, width="stretch")
    st.caption(
        "Perbedaan mencolok antara **mean** dan **median** serta nilai **skewness** ekstrem "
        "(mis. pada `NPM`, `PER`, `PBV`, `ROE`, dan `Annual Return (%)`) menunjukkan keberadaan outlier yang memotivasi tahap preprocessing."
    )

    with st.expander("Lihat Pratinjau Data Mentah & Kualitas Kolom"):
        st.dataframe(
            filtered_df[[
                "Ticker", "Sector", "ROE", "NPM", "PER", "PBV",
                "Annual Return (%)", "Volatility (%)", "Max Drawdown (%)",
                "Fund_Cluster_Short", "Price_Cluster_Short",
            ]],
            width="stretch",
            hide_index=True,
        )
        quality_df = pd.DataFrame({
            "Kolom": filtered_df.columns,
            "Tipe Data": filtered_df.dtypes.astype(str).values,
            "Non-Null": filtered_df.notna().sum().values,
            "Missing": filtered_df.isna().sum().values,
        })
        st.dataframe(quality_df, width="stretch", hide_index=True)

with tab_eda:
    st.subheader("1. Distribusi Variabel & Deteksi Outlier")
    c_var, c_hue, c_out = st.columns([2, 2, 1.5])
    with c_var:
        eda_var = st.selectbox("Pilih Variabel:", options=FEATURE_COLS, index=1)
    with c_hue:
        color_by = st.selectbox(
            "Warnai Berdasarkan:",
            options=["Fund_Cluster_Short", "Price_Cluster_Short", "Sector"],
        )
    with c_out:
        use_iqr_trim = st.checkbox("Fokus rentang non-ekstrem (P5–P95)", value=False)

    eda_plot_df = filtered_df.copy()
    if use_iqr_trim and len(eda_plot_df) >= 10:
        low_q, high_q = eda_plot_df[eda_var].quantile([0.05, 0.95])
        eda_plot_df = eda_plot_df[(eda_plot_df[eda_var] >= low_q) & (eda_plot_df[eda_var] <= high_q)]

    fig_hist = px.histogram(
        eda_plot_df,
        x=eda_var,
        color=color_by,
        marginal="box",
        nbins=20,
        hover_name="Ticker",
        hover_data=["Sector", "ROE", "NPM", "PER", "PBV", "Annual Return (%)"],
        title=f"Histogram & Boxplot: {eda_var}",
    )
    st.plotly_chart(fig_hist, width="stretch")

    col_corr, col_sec_eda = st.columns(2)
    with col_corr:
        st.subheader("2. Matriks Korelasi Fitur")
        corr_method = st.radio(
            "Metode Korelasi:",
            options=["spearman", "pearson"],
            format_func=lambda m: "Spearman (Tahan Outlier)" if m == "spearman" else "Pearson (Linear)",
            horizontal=True,
        )
        corr_matrix = filtered_df[FEATURE_COLS].corr(method=corr_method).round(2)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title=f"Korelasi {corr_method.capitalize()} Antar Fitur",
        )
        st.plotly_chart(fig_corr, width="stretch")

    with col_sec_eda:
        st.subheader("3. Perbandingan Median per Sektor")
        sec_metric = st.selectbox(
            "Metrik Sektoral:",
            options=FEATURE_COLS,
            index=0,
            key="eda_sector_metric",
        )
        sec_median = (
            filtered_df.groupby("Sector")[sec_metric]
            .median()
            .reset_index()
            .sort_values(sec_metric, ascending=True)
        )
        fig_sec_med = px.bar(
            sec_median,
            x=sec_metric,
            y="Sector",
            orientation="h",
            text_auto=".2f",
            color=sec_metric,
            color_continuous_scale="Tealgrn",
            title=f"Median {sec_metric} per Sektor",
        )
        fig_sec_med.update_layout(coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(fig_sec_med, width="stretch")

    st.subheader("4. Sebaran Multi-Variabel Pasca Preprocessing (Skala Robust)")
    scaled_filtered = scaled_full.loc[filtered_df.index].copy()
    scaled_filtered["Ticker"] = filtered_df["Ticker"].values
    scaled_melted = scaled_filtered.melt(
        id_vars="Ticker",
        value_vars=FEATURE_COLS,
        var_name="Variabel",
        value_name="Nilai Terskala (IQR)",
    )
    fig_multi_box = px.box(
        scaled_melted,
        x="Variabel",
        y="Nilai Terskala (IQR)",
        hover_name="Ticker",
        points="outliers",
        title="Perbandingan Boxplot 7 Fitur Setelah Transformasi & RobustScaler (Median = 0, IQR = 1)",
    )
    fig_multi_box.add_hline(y=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig_multi_box, width="stretch")

with tab_prep:
    st.subheader("Skema Preprocessing Data")
    spec_table = pd.DataFrame(PREPROCESSING_SPEC)[["Variabel", "Transformasi", "Scaling", "Alasan"]]
    st.dataframe(spec_table, width="stretch", hide_index=True)

    st.markdown(
        """
        ### Ringkasan Alasan Metode Preprocessing
        1. **`Signed Log` (`sign(x) · ln(1 + |x|)`) pada `NPM` dan `PER`:**
           Rasio margin laba (`NPM`) dan valuasi (`PER`) memuat **nilai negatif** pada emiten yang masih merugi
           (seperti `MPRO`, `SRAJ`, `FILM`, `GOTO`, `BELI`) sekaligus nilai **positif sangat besar** (ratusan kali).
           Logaritma standar tidak terdefinisi untuk angka negatif, sehingga *Signed Log* mempertahankan arah tanda (+/-)
           sambil memampatkan skala ekstrem kedua sisi.
        2. **`Log1p` (`ln(1 + x)`) pada `PBV`:**
           Seluruh nilai `PBV` bernilai positif (minimum `0.71`), tetapi sangat miring ke kanan (*right-skewed*) akibat
           emiten *hyper-valuation* (`MLPT` `154.51`, `SRAJ` `151.39`, `MPRO` `142.05`, `BREN` `121.87`, `DCII` `119.02`).
           `Log1p` menekan ekor kanan secara monotonik tanpa mengubah peringkat relatif antar emiten.
        3. **Tanpa Transformasi (`None`) pada `ROE`, `Annual Return`, `Volatility`, dan `Max Drawdown`:**
           Variabel *Price Behavior* dan `ROE` dipertahankan pada skala linear aslinya agar interpretasi jarak risiko-imbal hasil
           tetap alami—termasuk membiarkan anomali ekstrem seperti lonjakan parabolik `MORA` tetap terdeteksi jelas.
        4. **`RobustScaler` (`(x - Q2) / (Q3 - Q1)`) pada Seluruh Variabel:**
           Alih-alih menggunakan rata-rata (*mean*) dan simpangan baku (*std*) seperti `StandardScaler` yang mudah tertarik oleh
           nilai ekstrem, `RobustScaler` memusatkan data pada **Median ($Q_2$)** dan menskalakan dengan **Interquartile Range (IQR)**
           sehingga komputasi jarak pada algoritma **K-Medoids** tidak didominasi oleh segelintir *outlier*.
        """
    )

    st.subheader("Visualisasi Dampak Preprocessing (Sebelum vs Sesudah)")
    prep_var_label = st.selectbox(
        "Pilih Variabel untuk Membandingkan Distribusi:",
        options=[spec["Variabel"] for spec in PREPROCESSING_SPEC],
        index=1,
    )
    selected_spec = next(spec for spec in PREPROCESSING_SPEC if spec["Variabel"] == prep_var_label)
    col_name = selected_spec["Kolom"]

    raw_series = filtered_df[col_name]
    proc_series = scaled_full.loc[filtered_df.index, col_name]

    c_before, c_after = st.columns(2)
    with c_before:
        fig_raw = px.histogram(
            x=raw_series,
            nbins=20,
            marginal="box",
            labels={"x": f"{col_name} (Raw)"},
            title=f"Sebelum Preprocessing (Skewness: {raw_series.skew():.2f})",
            color_discrete_sequence=["#EF553B"],
        )
        st.plotly_chart(fig_raw, width="stretch")

    with c_after:
        fig_proc = px.histogram(
            x=proc_series,
            nbins=20,
            marginal="box",
            labels={"x": f"{col_name} ({selected_spec['Transformasi']} + RobustScaler)"},
            title=f"Sesudah Preprocessing (Skewness: {proc_series.skew():.2f})",
            color_discrete_sequence=["#00CC96"],
        )
        st.plotly_chart(fig_proc, width="stretch")

    skew_compare = pd.DataFrame({
        "Variabel": [spec["Variabel"] for spec in PREPROCESSING_SPEC],
        "Transformasi": [spec["Transformasi"] for spec in PREPROCESSING_SPEC],
        "Skewness Awal": [round(df[spec["Kolom"]].skew(), 2) for spec in PREPROCESSING_SPEC],
        "Skewness Pasca Preprocessing": [round(scaled_full[spec["Kolom"]].skew(), 2) for spec in PREPROCESSING_SPEC],
    })
    st.dataframe(skew_compare, width="stretch", hide_index=True)

    st.subheader("Referensi")
    st.markdown(
        """
        - **John, J. A., & Draper, N. R. (1980).** *An Alternative Family of Transformations.* Journal of the Royal Statistical Society: Series C (Applied Statistics), 29(2), 190–197. (Transformasi *modulus / signed-log* untuk data berdistribusi miring yang mencakup nilai positif dan negatif).
        - **Webber, J. B. W. (2012).** *A bi-symmetric log transformation for wide-range data.* Measurement Science and Technology, 24(2), 027001. (Formulasi transformasi logaritmik dua-arah untuk data dengan rentang skala lebar lintas nol).
        - **Pedregosa, F., et al. (2011) & Scikit-learn Documentation.** *Scikit-learn: Machine Learning in Python (`sklearn.preprocessing.RobustScaler`).* Journal of Machine Learning Research, 12, 2825–2830. (Standardisasi berbasis median dan kuartil/IQR yang tahan terhadap *outlier*).
        - **Kaufman, L., & Rousseeuw, P. J. (1990).** *Finding Groups in Data: An Introduction to Cluster Analysis.* John Wiley & Sons. (Algoritma K-Medoids / PAM yang menggunakan objek representatif *medoid* sehingga lebih tahan terhadap *outlier* dibanding K-Means).
        - **Tukey, J. W. (1977).** *Exploratory Data Analysis.* Addison-Wesley. (Fondasi analisis distribusi berbasis kuartil, IQR, dan visualisasi boxplot dalam EDA).
        """
    )

with tab_matrix:
    st.subheader("Matriks Silang (Fundamental × Price Behavior)")
    cross_tab = pd.crosstab(
        filtered_df["Fund_Cluster_Short"],
        filtered_df["Price_Cluster_Short"],
    )
    fig_heatmap = px.imshow(
        cross_tab,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Price Behavior Cluster", y="Fundamental Cluster", color="Jumlah Saham"),
        aspect="auto",
    )
    st.plotly_chart(fig_heatmap, width="stretch")

    st.subheader(f"Daftar Emiten Terfilter ({len(filtered_df)} Saham)")
    st.dataframe(
        filtered_df[[
            "Ticker", "Sector", "Fund_Cluster_Short", "Price_Cluster_Short",
            "ROE", "NPM", "PER", "PBV",
            "Annual Return (%)", "Volatility (%)", "Max Drawdown (%)",
        ]].sort_values(by="Ticker"),
        width="stretch",
        hide_index=True,
    )

with tab_risk:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Peta Risiko vs Imbal Hasil (Price Behavior)")
        exclude_mora = st.checkbox(
            "Sembunyikan Outlier Ekstrem (MORA) agar skala terbaca jelas",
            value=True,
        )
        plot_price_df = filtered_df[filtered_df["Ticker"] != "MORA"] if exclude_mora else filtered_df

        fig_price = px.scatter(
            plot_price_df,
            x="Volatility (%)",
            y="Annual Return (%)",
            color="Price_Cluster_Short",
            size="Volatility (%)",
            hover_name="Ticker",
            hover_data=["Sector", "Max Drawdown (%)", "Fund_Cluster_Short"],
            title="Volatilitas vs Annual Return",
        )
        st.plotly_chart(fig_price, width="stretch")

    with col2:
        st.subheader("Peta Profitabilitas vs Valuasi (Fundamental)")
        fig_fund = px.scatter(
            filtered_df,
            x="ROE",
            y="PBV",
            color="Fund_Cluster_Short",
            hover_name="Ticker",
            hover_data=["Sector", "NPM", "PER", "Price_Cluster_Short"],
            log_y=True,
            title="ROE (%) vs PBV (Skala Log)",
        )
        st.plotly_chart(fig_fund, width="stretch")

with tab_medoid:
    st.subheader("Median Metrik & Medoid Benchmark per Klaster")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Profil Median Klaster Fundamental**")
        med_fund = df.groupby("Fund_Cluster_Short")[["ROE", "NPM", "PER", "PBV"]].median().round(2)
        st.dataframe(med_fund, width="stretch")
        st.caption("Medoid Benchmark: **ICBP** (Core Quality), **AMMN** (Low-ROE/Expensive), **IMPC** (Hyper-Valuation), **GOTO** (Cash-Burn)")

    with c2:
        st.markdown("**2. Profil Median Klaster Price Behavior**")
        med_price = df.groupby("Price_Cluster_Short")[["Annual Return (%)", "Volatility (%)", "Max Drawdown (%)"]].median().round(2)
        st.dataframe(med_price, width="stretch")
        st.caption("Medoid Benchmark: **BBNI** (Defensive), **ADMR** (Moderate-High Beta), **FILM** (High-Momentum), **MORA** (Parabolic Outlier)")
