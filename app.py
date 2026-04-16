################################################################
# SCOUTIUM YETENEK AVCILIĞI - STREAMLİT DASHBOARD
# Futbol scout puanlarına göre oyuncu potansiyelini tahmin eden
# makine öğrenmesi web uygulaması.
################################################################

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# ---------------------------------------------------------------
# SAYFA YAPISI VE TEMEL AYARLAR
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Scoutium Yetenek Avcılığı",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------
# ÖZEL CSS STİLLERİ - Modern ve Şık Görünüm
# ---------------------------------------------------------------
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Genel arka plan rengi */
    .stApp {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
        font-family: 'Inter', sans-serif;
    }

    /* Ana içerik alanı */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
        border-right: 1px solid #30363d;
    }
    [data-testid="stSidebar"] .css-1d391kg {
        padding-top: 2rem;
    }

    /* Sidebar radio butonları */
    [data-testid="stSidebar"] .stRadio > label {
        color: #8b949e !important;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    [data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] p {
        color: #c9d1d9;
        font-size: 0.95rem;
        font-weight: 500;
    }

    /* Başlık kartı */
    .header-card {
        background: linear-gradient(135deg, #238636 0%, #1f6feb 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(35, 134, 54, 0.25);
    }
    .header-card h1 {
        color: white;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
    }
    .header-card p {
        color: rgba(255,255,255,0.8);
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
        font-weight: 400;
    }

    /* Metrik kartları */
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        margin-bottom: 1rem;
    }
    .metric-card:hover {
        border-color: #388bfd;
        box-shadow: 0 0 20px rgba(56, 139, 253, 0.15);
        transform: translateY(-2px);
    }
    .metric-card .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #58a6ff;
        line-height: 1;
    }
    .metric-card .metric-label {
        font-size: 0.85rem;
        color: #8b949e;
        margin-top: 0.4rem;
        font-weight: 500;
    }

    /* Bölüm başlıkları */
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #e6edf3;
        border-left: 4px solid #238636;
        padding-left: 0.75rem;
        margin: 1.5rem 0 1rem 0;
    }

    /* Bilgi kutuları */
    .info-box {
        background: rgba(31, 111, 235, 0.1);
        border: 1px solid rgba(31, 111, 235, 0.4);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        color: #79c0ff;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }

    /* Başarı kutusu */
    .success-box {
        background: rgba(35, 134, 54, 0.15);
        border: 1px solid rgba(35, 134, 54, 0.5);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .success-box .score-number {
        font-size: 3.5rem;
        font-weight: 800;
        color: #3fb950;
        line-height: 1;
    }
    .success-box .score-label {
        color: #7ee787;
        font-size: 1rem;
        margin-top: 0.25rem;
    }

    /* Tahmin sonuç kartı */
    .prediction-card {
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1.5rem 0;
    }
    .prediction-highlighted {
        background: linear-gradient(135deg, rgba(255,215,0,0.15) 0%, rgba(255,140,0,0.1) 100%);
        border: 2px solid rgba(255,215,0,0.5);
        box-shadow: 0 0 40px rgba(255,215,0,0.1);
    }
    .prediction-average {
        background: linear-gradient(135deg, rgba(56,139,253,0.15) 0%, rgba(31,111,235,0.1) 100%);
        border: 2px solid rgba(56,139,253,0.5);
        box-shadow: 0 0 40px rgba(56,139,253,0.1);
    }
    .prediction-label {
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .prediction-sublabel {
        font-size: 1rem;
        opacity: 0.8;
        font-weight: 400;
    }

    /* Dataframe renkleri */
    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
    }

    /* Buton stili */
    .stButton > button {
        background: linear-gradient(135deg, #238636, #1f6feb);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(35,134,54,0.3);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(35,134,54,0.4);
    }

    /* Slider */
    .stSlider [data-testid="stTickBar"] {
        color: #8b949e;
    }

    /* Tab benzeri sidebar nav öğeleri için ek stil */
    div[data-testid="stSidebar"] hr {
        border-color: #30363d;
    }

    /* Spinner */
    .stSpinner {
        color: #238636 !important;
    }

    /* Genel metin rengi */
    p, li {
        color: #c9d1d9;
    }

    h1, h2, h3 {
        color: #e6edf3 !important;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# VERİ OKUMA VE ÖN İŞLEME FONKSİYONLARI (CACHE'Lİ)
# Her butona basıldığında yeniden hesaplanmaz → performans!
# =========================================================

@st.cache_data
def veri_yukle():
    """
    Ham CSV dosyalarını okur ve birleştirir.
    @st.cache_data sayesinde tek seferinde çalışır.
    """
    df_attr = pd.read_csv("scoutium_attributes.csv", sep=";")
    df_pot  = pd.read_csv("scoutium_potential_labels.csv", sep=";")

    # İki dosyayı 4 ortak değişken üzerinden birleştir
    df_birlesik = pd.merge(
        df_attr, df_pot,
        how='left',
        on=["task_response_id", 'match_id', 'evaluator_id', "player_id"]
    )

    # Kaleci (position_id=1) ve below_average'ı kaldır
    df_birlesik = df_birlesik[df_birlesik["position_id"] != 1]
    df_birlesik = df_birlesik[df_birlesik["potential_label"] != "below_average"]

    return df_birlesik


@st.cache_data
def on_isle_ve_ozellik_cikar(df_raw: pd.DataFrame):
    """
    Pivot tablo oluşturur, özellik çıkarımı yapar ve ölçeklendirir.
    Ham DataFrame alıp işlenmiş halini döndürür.
    Tüm ara adımlar (pivot, flag, scaler) burada yapılır.

    Dönen değerler:
      pt            : StandardScaler uygulanmış nihai DataFrame
      num_cols_raw  : Ham attribute ID sütun listesi
      le            : LabelEncoder (potential_label için)
      scaler        : Eğitilmiş StandardScaler nesnesi
      num_cols_final: Scaler'ın uygulandığı sütun listesi (sıra önemli!)
      raw_stats     : Ölçekleme ÖNCESİ ham istatistikler (slider aralıkları için)
    """
    # Pivot tablo — her oyuncu bir satır, attribute'lar sütun
    pt = pd.pivot_table(
        df_raw,
        values="attribute_value",
        columns="attribute_id",
        index=["player_id", "position_id", "potential_label"]
    )
    pt = pt.reset_index(drop=False)
    pt.columns = [str(col) for col in pt.columns]

    # Sayısal attribute sütunları (ilk 3 index sütunu hariç)
    num_cols_raw = list(pt.columns[3:])

    # ── Özellik Çıkarımı ────────────────────────────────────────
    pt["min"]    = pt[num_cols_raw].min(axis=1)
    pt["max"]    = pt[num_cols_raw].max(axis=1)
    pt["sum"]    = pt[num_cols_raw].sum(axis=1)
    pt["mean"]   = pt[num_cols_raw].mean(axis=1)
    pt["median"] = pt[num_cols_raw].median(axis=1)

    # Mentality: defans mı hücum mu?
    pt["mentality"] = pt["position_id"].apply(
        lambda x: "defender" if x in [2, 3, 4, 5] else "attacker"
    )

    # FLAG değişkenleri: ortalama + std üzerinde ise 1, değilse 0
    for col in num_cols_raw:
        threshold = pt[col].mean() + pt[col].std()
        pt[col + "_FLAG"] = (pt[col] >= threshold).astype(int)

    flag_cols = [c for c in pt.columns if "_FLAG" in c]
    pt["counts"]     = pt[flag_cols].sum(axis=1)
    pt["countRatio"] = pt["counts"] / len(flag_cols)

    # ── Label Encoding ──────────────────────────────────────────
    le = LabelEncoder()
    pt["potential_label"] = le.fit_transform(pt["potential_label"])
    # average=0, highlighted=1  |  attacker=0, defender=1
    pt["mentality"] = LabelEncoder().fit_transform(pt["mentality"])

    # ── ÖLÇEKLEME ÖNCESİ ham istatistikleri kaydet ──────────────
    # (Tahmin sekmesindeki slider'lara anlamlı aralık göstermek için)
    yeni_ozellikler = ["counts", "countRatio", "min", "max", "sum", "mean", "median"]
    num_cols_final  = num_cols_raw + yeni_ozellikler

    raw_stats = {}  # {sütun_adı: {"min":..., "max":..., "median":...}}
    for col in num_cols_final:
        raw_stats[col] = {
            "min":    float(pt[col].min()),
            "max":    float(pt[col].max()),
            "median": float(pt[col].median()),
        }

    # ── Ölçeklendirme (StandardScaler) ─────────────────────────
    scaler = StandardScaler()
    pt[num_cols_final] = scaler.fit_transform(pt[num_cols_final])

    return pt, num_cols_raw, le, scaler, num_cols_final, raw_stats


@st.cache_data
def X_y_hazirla(pt: pd.DataFrame):
    """
    Model girdisi X ve hedef y'yi pivot tablodan ayırır.
    """
    y = pt["potential_label"]
    X = pt.drop(["potential_label", "player_id"], axis=1)
    return X, y


# =========================================================
# YARDIMCI FONKSİYONLAR
# =========================================================

def model_sec(model_adi: str):
    """Seçilen modelin sklearn nesnesini döndürür."""
    modeller = {
        "LightGBM":            LGBMClassifier(verbose=-1, random_state=46, n_estimators=300),
        "XGBoost":             XGBClassifier(eval_metric='logloss', random_state=46, n_estimators=200),
        "Random Forest":       RandomForestClassifier(random_state=46, n_estimators=200),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=46),
    }
    return modeller[model_adi]


def feature_importance_deger(model, feature_names):
    """
    Modelin özellik önem değerlerini döndürür.
    - Ağaç tabanlı modeller (RF, LGB, XGB): feature_importances_ kullanır.
    - Logistic Regression: coef_ mutlak değerini kullanır (binary sınıflandırma).
    """
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_
    elif hasattr(model, "coef_"):
        # LR'de coef_ shape: (1, n_features) — mutlak değer al
        return np.abs(model.coef_[0])
    else:
        return np.zeros(len(feature_names))


def plotly_theme():
    """
    Tüm grafiklerde ortak Plotly tema ayarları.
    NOT: xaxis/yaxis burada YOK — her grafik kendi eksen ayarını verir.
    Böylece 'multiple values for keyword argument yaxis' hatası önlenir.
    """
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c9d1d9", family="Inter"),
    )


# =========================================================
# SIDEBAR NAVİGASYON
# =========================================================

with st.sidebar:
    # Logo & Başlık
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 2rem 0;">
        <div style="font-size: 3.5rem;">⚽</div>
        <div style="font-size: 1.3rem; font-weight: 800; color: #e6edf3; margin-top: 0.5rem;">
            Scoutium
        </div>
        <div style="font-size: 0.8rem; color: #8b949e; margin-top: 0.2rem;">
            Yetenek Avcılığı Analizi
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p style="color:#8b949e; font-size:0.75rem; font-weight:700; letter-spacing:0.1em; text-transform:uppercase; margin-bottom:0.5rem;">Navigasyon</p>', unsafe_allow_html=True)

    sayfa = st.radio(
        label="Sayfa seçin",
        options=[
            "📊  Keşifçi Veri Analizi",
            "🤖  Model Deneme",
            "🎯  Tahmin — Prediction",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Veri Özeti — sidebar footer
    st.markdown('<p style="color:#8b949e; font-size:0.75rem; font-weight:700; letter-spacing:0.1em; text-transform:uppercase; margin-bottom:0.5rem;">Veri Seti</p>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.85rem; color:#8b949e; line-height:1.8;">
        📁 scoutium_attributes.csv<br>
        📁 scoutium_potential_labels.csv<br>
        🎯 Hedef: potential_label<br>
        🏷️ Sınıflar: average / highlighted
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p style="color:#484f58; font-size:0.75rem; text-align:center;">Antigravity • 2026</p>', unsafe_allow_html=True)


# =========================================================
# VERİYİ YÜKLE — Her sayfa için ortak (cache'li)
# =========================================================

with st.spinner("Veriler yükleniyor..."):
    df_raw                                            = veri_yukle()
    pt, num_cols_raw, le, scaler, num_cols_final, raw_stats = on_isle_ve_ozellik_cikar(df_raw)
    X, y                                              = X_y_hazirla(pt)


# =========================================================
# SEKME 1: KEŞİFÇİ VERİ ANALİZİ (EDA)
# =========================================================

if sayfa == "📊  Keşifçi Veri Analizi":

    st.markdown("""
    <div class="header-card">
        <h1>📊 Keşifçi Veri Analizi</h1>
        <p>İşlenmiş pipeline çıktısının görsel ve istatistiksel incelemesi</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Metrik Kartları ──────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(pt)}</div>
            <div class="metric-label">Oyuncu Sayısı</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(X.columns)}</div>
            <div class="metric-label">Toplam Özellik</div>
        </div>""", unsafe_allow_html=True)

    with col3:
        highlighted_oran = round(y.mean() * 100, 1)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{highlighted_oran}%</div>
            <div class="metric-label">Highlighted Oranı</div>
        </div>""", unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(num_cols_raw)}</div>
            <div class="metric-label">Ham Attribute</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── İlk 5 Satır ─────────────────────────────────────────────
    st.markdown('<div class="section-header">İşlenmiş Verinin İlk 5 Satırı</div>', unsafe_allow_html=True)

    goster_sutunlar = ["player_id", "position_id", "potential_label", "sum", "counts", "countRatio", "mean", "median", "mentality"]
    st.dataframe(
        pt[goster_sutunlar].head(5).style
            .format({c: "{:.3f}" for c in ["sum","counts","countRatio","mean","median"]}),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown('<div class="info-box">💡 potential_label: 0 = Average, 1 = Highlighted | mentality: 0 = Attacker, 1 = Defender</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Hedef Değişken Dağılımı + Position Dağılımı ─────────────
    st.markdown('<div class="section-header">Hedef Değişken ve Pozisyon Dağılımı</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        hedef_sayim = y.value_counts().reset_index()
        hedef_sayim.columns = ["Sınıf", "Sayı"]
        hedef_sayim["Etiket"] = hedef_sayim["Sınıf"].map({0: "Average", 1: "Highlighted"})

        fig_hedef = px.pie(
            hedef_sayim,
            values="Sayı",
            names="Etiket",
            color_discrete_sequence=["#1f6feb", "#3fb950"],
            hole=0.55,
        )
        fig_hedef.update_traces(textfont_size=14, textfont_color="white")
        fig_hedef.update_layout(
            title=dict(text="Hedef Değişken Dağılımı", font=dict(size=15, color="#e6edf3")),
            **plotly_theme(),
            legend=dict(font=dict(color="#c9d1d9")),
            showlegend=True,
        )
        st.plotly_chart(fig_hedef, use_container_width=True)

    with col_b:
        pos_map = {2:"Stoper", 3:"Sol Bek", 4:"Sağ Bek", 5:"Defans Orta", 6:"Orta Saha", 7:"İleri Orta Saha", 8:"Kanat", 9:"Forvet"}
        pos_sayim = pt["position_id"].map(pos_map).value_counts().reset_index()
        pos_sayim.columns = ["Pozisyon", "Sayı"]

        fig_pos = px.bar(
            pos_sayim, x="Sayı", y="Pozisyon", orientation="h",
            color="Sayı",
            color_continuous_scale=["#1f6feb", "#3fb950"],
        )
        fig_pos.update_layout(
            title=dict(text="Pozisyon Dağılımı", font=dict(size=15, color="#e6edf3")),
            coloraxis_showscale=False,
            yaxis=dict(gridcolor="#21262d", linecolor="#30363d", categoryorder="total ascending"),
            xaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
            **plotly_theme(),
        )
        st.plotly_chart(fig_pos, use_container_width=True)

    st.markdown("---")

    # ── Üretilen Özelliklerin Dağılımı (sum, counts, mean) ──────
    st.markdown('<div class="section-header">Üretilen Özelliklerin Sınıfa Göre Dağılımı</div>', unsafe_allow_html=True)

    ozellikler = ["sum", "counts", "countRatio", "mean", "median"]
    col_x, col_y = st.columns(2)

    for i, ozellik in enumerate(ozellikler):
        hedef = y.map({0: "Average", 1: "Highlighted"})
        df_plot = pd.DataFrame({"Değer": pt[ozellik], "Sınıf": hedef})

        fig_box = px.box(
            df_plot, x="Sınıf", y="Değer",
            color="Sınıf",
            color_discrete_map={"Average": "#1f6feb", "Highlighted": "#3fb950"},
            points="outliers",
        )
        fig_box.update_layout(
            title=dict(text=f"'{ozellik}' Özelliği — Sınıfa Göre", font=dict(size=13, color="#e6edf3")),
            showlegend=False,
            height=320,
            xaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
            yaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
            **plotly_theme(),
        )
        if i % 2 == 0:
            with col_x:
                st.plotly_chart(fig_box, use_container_width=True)
        else:
            with col_y:
                st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("---")

    # ── Korelasyon Isı Haritası (türetilmiş özellikler) ─────────
    st.markdown('<div class="section-header">Türetilmiş Özelliklerin Korelasyon Matrisi</div>', unsafe_allow_html=True)

    korelasyon_cols = ["sum", "counts", "countRatio", "min", "max", "mean", "median", "mentality", "potential_label"]
    corr_mat = pt[korelasyon_cols].corr().round(2)

    fig_corr = px.imshow(
        corr_mat,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        aspect="auto",
    )
    fig_corr.update_layout(
        **plotly_theme(),
        height=480,
        coloraxis_colorbar=dict(tickfont=dict(color="#c9d1d9")),
    )
    st.plotly_chart(fig_corr, use_container_width=True)


# =========================================================
# SEKME 2: MODEL DENEME
# =========================================================

elif sayfa == "🤖  Model Deneme":

    st.markdown("""
    <div class="header-card">
        <h1>🤖 Model Deneme</h1>
        <p>LightGBM, XGBoost ve Random Forest ile cross-validation karşılaştırması</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Model Seçimi ─────────────────────────────────────────────
    st.markdown('<div class="section-header">Model Seçimi</div>', unsafe_allow_html=True)

    col_sel, col_cv = st.columns([3, 1])
    with col_sel:
        secilen_model = st.selectbox(
            "Eğitmek istediğiniz modeli seçin:",
            ["LightGBM", "XGBoost", "Random Forest", "Logistic Regression"],
            key="model_secimi",
        )
    with col_cv:
        cv_katlari = st.number_input("CV Katı", min_value=3, max_value=10, value=5, step=1)

    model_aciklamalari = {
        "LightGBM":            "🟢 Gradient Boosting tabanlı, hızlı ve hafif bellek kullanan bir boosting algoritması. Büyük veri setlerinde idealdir.",
        "XGBoost":             "🔵 Extreme Gradient Boosting — regularizasyon desteği ile overfitting'e dayanıklı, en popüler boosting yöntemlerinden.",
        "Random Forest":       "🟡 Birden fazla karar ağacının oylama ile karar verdiği ensemble yöntemi. Aşırı öğrenmeye karşı güçlüdür.",
        "Logistic Regression": "🔴 Klasik istatistiksel sınıflandırma yöntemi. Yorumlanabilirliği yüksek, katsayılar (coef_) ile özellik önemini gösterir.",
    }
    st.markdown(f'<div class="info-box">{model_aciklamalari[secilen_model]}</div>', unsafe_allow_html=True)

    # ── Eğit Butonu ──────────────────────────────────────────────
    if st.button(f"🚀  {secilen_model} Modelini Eğit ve Değerlendir"):

        with st.spinner(f"{secilen_model} modeli {cv_katlari}-Fold CV ile değerlendiriliyor..."):
            model = model_sec(secilen_model)

            # Cross-validation — birden fazla metrik
            metrikler = ["accuracy", "roc_auc", "f1", "precision", "recall"]
            cv_sonuclar = {}
            for metrik in metrikler:
                skorlar = cross_val_score(model, X, y, scoring=metrik, cv=cv_katlari, n_jobs=-1)
                cv_sonuclar[metrik] = (skorlar.mean(), skorlar.std())

            # Tüm veri ile fit et (feature importance için)
            model.fit(X, y)

        st.success("✅ Model başarıyla değerlendirildi!")
        st.markdown("---")

        # ── Skor Kartları ─────────────────────────────────────────
        st.markdown('<div class="section-header">Cross-Validation Sonuçları</div>', unsafe_allow_html=True)

        metrik_isimleri = {
            "accuracy":  ("Accuracy",  "🎯"),
            "roc_auc":   ("ROC-AUC",   "📈"),
            "f1":        ("F1 Score",  "⚖️"),
            "precision": ("Precision", "🔍"),
            "recall":    ("Recall",    "📡"),
        }

        cols_met = st.columns(5)
        for idx, (m, (mean, std)) in enumerate(cv_sonuclar.items()):
            isim, emoji = metrik_isimleri[m]
            renk = "#3fb950" if mean > 0.75 else "#f78166" if mean < 0.60 else "#e3b341"
            with cols_met[idx]:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size:1.5rem;">{emoji}</div>
                    <div class="metric-value" style="color:{renk}; font-size:1.8rem;">{mean:.3f}</div>
                    <div class="metric-label">{isim}</div>
                    <div style="font-size:0.75rem; color:#484f58; margin-top:0.2rem;">±{std:.3f}</div>
                </div>""", unsafe_allow_html=True)

        # Accuracy büyük gösterim
        acc_mean, acc_std = cv_sonuclar["accuracy"]
        st.markdown(f"""
        <div class="success-box" style="margin-top:1rem;">
            <div style="font-size:0.9rem; color:#8b949e; margin-bottom:0.5rem;">{secilen_model} — {cv_katlari}-Fold CV Accuracy</div>
            <div class="score-number">{acc_mean:.1%}</div>
            <div class="score-label">± {acc_std:.3f} standart sapma</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # ── Feature Importance Grafiği ─────────────────────────────
        st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)

        # Ağaç modelleri → feature_importances_, LR → |coef_|
        fi = pd.DataFrame({
            "Özellik": X.columns,
            "Önem":    feature_importance_deger(model, X.columns)
        }).sort_values("Önem", ascending=False).head(20)

        fi_baslik = "Katsayı Mutlak Değerleri (|coef_|)" if secilen_model == "Logistic Regression" else "Feature Importance"

        # Renk gradyanı: en önemli = yeşil, az önemli = mavi
        renkler = [f"rgba({int(35+i*10)},{int(134-i*4)},{int(54+i*3)},0.85)" for i in range(len(fi))][::-1]

        fig_fi = go.Figure(go.Bar(
            x=fi["Önem"],
            y=fi["Özellik"],
            orientation="h",
            marker=dict(
                color=fi["Önem"],
                colorscale=[[0, "#1f6feb"], [1, "#3fb950"]],
                showscale=False,
            ),
            text=[f"{v:.4f}" for v in fi["Önem"]],
            textposition="outside",
            textfont=dict(color="#8b949e", size=11),
        ))
        fig_fi.update_layout(
            **plotly_theme(),
            height=580,
            title=dict(text=f"{fi_baslik} — {secilen_model}", font=dict(size=15, color="#e6edf3")),
            yaxis=dict(categoryorder="total ascending", gridcolor="#21262d", linecolor="#30363d"),
            xaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
            margin=dict(l=10, r=80, t=50, b=20),
        )

        # ÖNEMLİ: Modeli session_state'e ÖNCE kaydet, sonra grafik çiz.
        # Böylece grafik hatası olsa bile Tahmin sekmesi modeli bulabilir.
        st.session_state["trained_model"]      = model
        st.session_state["trained_model_name"] = secilen_model

        st.plotly_chart(fig_fi, use_container_width=True)

    else:
        # Henüz buton basılmadıysa bilgi mesajı
        st.markdown("""
        <div style="text-align:center; padding: 4rem 2rem; color:#8b949e;">
            <div style="font-size:4rem; margin-bottom:1rem;">🤖</div>
            <div style="font-size:1.2rem; font-weight:600; color:#c9d1d9;">Modeli seçin ve "Eğit" butonuna basın</div>
            <div style="font-size:0.9rem; margin-top:0.5rem;">
                LightGBM, XGBoost veya Random Forest arasından birini seçerek cross-validation sonuçlarını ve feature importance grafiğini görün.
            </div>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# SEKME 3: TAHMİN — PREDICTION
# =========================================================

elif sayfa == "🎯  Tahmin — Prediction":

    st.markdown("""
    <div class="header-card">
        <h1>🎯 Tahmin — Prediction</h1>
        <p>Oyuncu özelliklerini girin ve anında Average / Highlighted tahmini alın</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Model Kontrolü ───────────────────────────────────────────
    if "trained_model" not in st.session_state:
        st.markdown("""
        <div style="text-align:center; padding:3rem; background:rgba(31,111,235,0.1);
             border:1px solid rgba(31,111,235,0.4); border-radius:12px; margin:2rem 0;">
            <div style="font-size:3rem;">⚠️</div>
            <div style="font-size:1.2rem; color:#79c0ff; font-weight:600; margin-top:1rem;">
                Önce Model Eğitin
            </div>
            <div style="font-size:0.95rem; color:#8b949e; margin-top:0.5rem;">
                Tahmin yapabilmek için sol menüden <b style="color:#c9d1d9;">"Model Deneme"</b> sekmesine geçip bir model eğitin.
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    model_tahmin   = st.session_state["trained_model"]
    model_adi_gost = st.session_state.get("trained_model_name", "Model")

    st.markdown(f'<div class="info-box">📦 Aktif Model: <b>{model_adi_gost}</b> — Eğitilmiş ve tahmine hazır</div>', unsafe_allow_html=True)

    # ── Feature Importance sıralamasını hesapla ──────────────────
    fi_df = pd.DataFrame({
        "Özellik": X.columns,
        "Önem":    feature_importance_deger(model_tahmin, X.columns)
    }).sort_values("Önem", ascending=False).reset_index(drop=True)

    # Tüm "scalable" ve "kullanıcıya gösterilebilir" özellikler
    # (raw_stats'ta olanlar = scaler'dan geçmiş anlamlı sayısal özellikler)
    tum_gosterilebilir = [f for f in fi_df["Özellik"] if f in raw_stats and f != "mentality"]

    # ── ANA Panel: 5 türetilmiş özellik ──────────────────────────
    oncelikli_sayisal = ["sum", "counts", "countRatio", "mean", "median"]
    slider_ozellikler = [o for o in oncelikli_sayisal if o in raw_stats]
    # Eksik varsa FI sıralamasından tamamla
    for feat in tum_gosterilebilir:
        if feat not in slider_ozellikler and len(slider_ozellikler) < 5:
            slider_ozellikler.append(feat)

    # Gelişmiş panelde gösterilecek bireysel attribute'lar
    # (ana slider'larda olmayanlar, FI sırasına göre ilk 10)
    gelismis_ozellikler = [
        f for f in tum_gosterilebilir
        if f not in slider_ozellikler
    ][:10]

    # ── Arayüz: Ana Slider'lar + Mentality Radio ─────────────────
    st.markdown('<div class="section-header">🎛️ Temel Özellikler</div>', unsafe_allow_html=True)

    # Kaç özellik kullanıldığını göster
    toplam_oge = len(X.columns)
    gosterilen_oge = len(slider_ozellikler) + len(gelismis_ozellikler) + 1  # +1 mentality
    medyan_oge  = toplam_oge - gosterilen_oge

    st.markdown(f"""
    <div style="background:rgba(35,134,54,0.08); border:1px solid rgba(35,134,54,0.3);
         border-radius:10px; padding:0.9rem 1.2rem; margin-bottom:1rem; font-size:0.88rem; color:#8b949e; line-height:1.8;">
        📐 Modelin gördüğü toplam özellik sayısı: <b style="color:#c9d1d9;">{toplam_oge}</b><br>
        ✅ Sizin kontrol ettiğiniz: <b style="color:#3fb950;">{len(slider_ozellikler)} temel + {len(gelismis_ozellikler)} gelişmiş + 1 mentalite = {gosterilen_oge} özellik</b><br>
        ⚙️ Geri kalan <b style="color:#e3b341;">{medyan_oge} özellik</b> (FLAG'lar, position_id) için
        eğitim verisinin <b style="color:#e3b341;">medyan/mod değerleri</b> kullanılır —
        yani <i>"sıradan bir oyuncu"</i> varsayımı yapılır.<br>
        💡 Daha hassas tahmin için aşağıdaki <b style="color:#c9d1d9;">Gelişmiş Ayarlar</b>'ı açın.
    </div>
    """, unsafe_allow_html=True)

    ozellik_meta = {
        "sum":        ("📊 Toplam Skor",      "Tüm özellik puanlarının toplamı"),
        "counts":     ("🚩 Üst Sınır Sayısı", "Ortalamanın üzerinde olan özellik adedi"),
        "countRatio": ("📐 Üst Sınır Oranı",  "counts / toplam özellik sayısı (0-1)"),
        "mean":       ("📈 Ortalama Skor",    "Özellik puanlarının aritmetik ortalaması"),
        "median":     ("📉 Medyan Skor",      "Özellik puanlarının medyanı"),
    }

    slider_deger   = {}  # ham kullanıcı değerleri
    col_sl1, col_sl2 = st.columns(2)
    sutun_esleme = {0: col_sl1, 1: col_sl2, 2: col_sl1, 3: col_sl2, 4: col_sl1}

    for i, ozellik in enumerate(slider_ozellikler):
        stats  = raw_stats[ozellik]          # ham min / max / median
        min_v  = stats["min"]
        max_v  = stats["max"]
        med_v  = stats["median"]
        etiket, aciklama = ozellik_meta.get(ozellik, (f"🔢 {ozellik}", ozellik))

        with sutun_esleme[i]:
            st.markdown(
                f'<div style="font-size:0.9rem; color:#e6edf3; font-weight:600; margin-bottom:0.1rem;">{etiket}</div>'
                f'<div style="font-size:0.78rem; color:#8b949e; margin-bottom:0.4rem;">{aciklama}</div>',
                unsafe_allow_html=True,
            )
            adim = max(round((max_v - min_v) / 200, 2), 0.01)
            val = st.slider(
                label=ozellik,
                min_value=round(min_v, 2),
                max_value=round(max_v, 2),
                value=round(med_v, 2),
                step=adim,
                key=f"slider_{ozellik}",
                label_visibility="collapsed",
            )
            slider_deger[ozellik] = val

    # ── Mentality: Radio buton (slider değil!) ──────────────────
    st.markdown("")
    st.markdown(
        '<div style="font-size:0.9rem; color:#e6edf3; font-weight:600; margin-bottom:0.2rem;">🧠 Mentalite (Pozisyon Grubu)</div>',
        unsafe_allow_html=True,
    )
    mentality_secim = st.radio(
        label="Mentalite",
        options=["⚔️  Hücum (Forvet / Orta Saha)", "🛡️  Defans (Stoper / Bek)"],
        horizontal=True,
        key="radio_mentality",
        label_visibility="collapsed",
    )
    # Hücum=0 (attacker → 0), Defans=1 (defender → 1) — LabelEncoder sırasıyla eşleşiyor
    mentality_deger = 0 if "Hücum" in mentality_secim else 1

    # ── Gelişmiş Ayarlar: Bireysel Attribute Slider'ları ─────────
    gelismis_deger = {}  # gelişmiş slider değerleri (ham)

    if gelismis_ozellikler:
        with st.expander(
            f"⚙️  Gelişmiş Ayarlar — Bireysel Attribute Skorları "
            f"(FI sıralamasına göre Top {len(gelismis_ozellikler)} bireysel özellik)",
            expanded=False,
        ):
            st.markdown("""
            <div style="font-size:0.85rem; color:#8b949e; margin-bottom:1rem; line-height:1.6;">
                Aşağıdaki slider'lar, modelin en çok önemsediği <b style="color:#c9d1d9;">bireysel scout
                attribute puanlarıdır</b>.<br>
                Bu özellikler normalde <i>eğitim verisi medyanına</i> sabitlenirdi;
                burada manuel olarak ayarlayabilirsiniz.<br>
                <b style="color:#e3b341;">Not:</b> Değerleri değiştirmek <b>sum, mean, median gibi türetilmiş
                özellikleri etkilemez</b> — onları temel panelden ayrıca ayarlayın.
            </div>
            """, unsafe_allow_html=True)

            # Attribute ID'sini okunabilir indekse çevir (kaçıncı attribute olduğu)
            attr_rank = {col: i+1 for i, col in enumerate(num_cols_raw)}

            gel_col1, gel_col2 = st.columns(2)
            gel_sutun = {0: gel_col1, 1: gel_col2}

            for j, ozellik in enumerate(gelismis_ozellikler):
                stats = raw_stats[ozellik]
                min_v = stats["min"]
                max_v = stats["max"]
                med_v = stats["median"]
                rank  = attr_rank.get(ozellik, "?")

                fi_rank = fi_df[fi_df["Özellik"] == ozellik].index[0] + 1  # FI sırası
                etiket  = f"🔢 Attribute #{rank}  (FI Sırası: {fi_rank})"
                aciklama = f"Scout ID: {ozellik} | Ham aralık: {min_v:.1f} – {max_v:.1f}"

                with gel_sutun[j % 2]:
                    st.markdown(
                        f'<div style="font-size:0.82rem; color:#e6edf3; font-weight:600; margin-bottom:0.1rem;">{etiket}</div>'
                        f'<div style="font-size:0.75rem; color:#484f58; margin-bottom:0.3rem;">{aciklama}</div>',
                        unsafe_allow_html=True,
                    )
                    adim = max(round((max_v - min_v) / 100, 1), 0.5)
                    val = st.slider(
                        label=ozellik,
                        min_value=round(min_v, 1),
                        max_value=round(max_v, 1),
                        value=round(med_v, 1),
                        step=adim,
                        key=f"gel_slider_{ozellik}",
                        label_visibility="collapsed",
                    )
                    gelismis_deger[ozellik] = val

    st.markdown("---")

    # ── Tahmin ───────────────────────────────────────────────────
    if st.button("🎯  Tahmin Yap"):

        # ── ADIM 1: Baseline satır — tüm scalable özellikler için
        #           ham medyan değeriyle doldur (gizli kalan özellikler için)
        raw_baseline = {col: raw_stats[col]["median"] for col in num_cols_final}

        # ── ADIM 2: Ana slider + Gelişmiş slider değerleriyle baseline'ı ez
        for ozellik, deger in {**slider_deger, **gelismis_deger}.items():
            if ozellik in raw_baseline:
                raw_baseline[ozellik] = deger

        # ── ADIM 3: num_cols_final SIRALAMASINA göre numpy dizisi yap
        #           ve scaler.transform() uygula — eğitimdeki pipeline ile birebir aynı
        raw_array   = np.array([[raw_baseline[col] for col in num_cols_final]])
        scaled_array = scaler.transform(raw_array)  # shape: (1, len(num_cols_final))

        # ── ADIM 4: X'in tüm sütunlarını içeren tam tahmin satırını oluştur
        #           Scalable olmayan sütunlar (FLAG'lar, position_id) için
        #           eğitim verisinin medyan/modunu kullan
        X_tahmin = pd.DataFrame(
            {col: [float(X[col].median())] for col in X.columns}
        )
        # Ölçeklenmiş değerleri yerleştir
        for i, col in enumerate(num_cols_final):
            if col in X_tahmin.columns:
                X_tahmin[col] = scaled_array[0, i]
        # Mentality (LabelEncoded, scalable değil) → direkt kullanıcı seçimi
        if "mentality" in X_tahmin.columns:
            X_tahmin["mentality"] = mentality_deger

        # ── ADIM 5: Tahmin
        tahmin       = model_tahmin.predict(X_tahmin)[0]
        tahmin_proba = model_tahmin.predict_proba(X_tahmin)[0]

        # ── Sonuç Kartı ───────────────────────────────────────────
        if tahmin == 1:
            st.markdown("""
            <div class="prediction-card prediction-highlighted">
                <div style="font-size:4rem; margin-bottom:0.5rem;">🌟</div>
                <div class="prediction-label" style="color:#ffd700;">HIGHLIGHTED</div>
                <div class="prediction-sublabel" style="color:rgba(255,215,0,0.7);">
                    Bu oyuncu parlak bir potansiyele sahip!
                </div>
            </div>
            """, unsafe_allow_html=True)
            conf_renk  = "#ffd700"
            conf_deger = tahmin_proba[1]
        else:
            st.markdown("""
            <div class="prediction-card prediction-average">
                <div style="font-size:4rem; margin-bottom:0.5rem;">⚽</div>
                <div class="prediction-label" style="color:#58a6ff;">AVERAGE</div>
                <div class="prediction-sublabel" style="color:rgba(88,166,255,0.7);">
                    Bu oyuncu ortalama performans göstermektedir.
                </div>
            </div>
            """, unsafe_allow_html=True)
            conf_renk  = "#58a6ff"
            conf_deger = tahmin_proba[0]

        # ── Güven Skoru + Olasılık Barı ───────────────────────────
        col_conf1, col_conf2 = st.columns([1, 2])
        with col_conf1:
            st.markdown(f"""
            <div class="metric-card" style="border-color:{conf_renk}40;">
                <div class="metric-value" style="color:{conf_renk};">{conf_deger:.1%}</div>
                <div class="metric-label">Model Güven Skoru</div>
            </div>""", unsafe_allow_html=True)

        with col_conf2:
            fig_prob = go.Figure(go.Bar(
                x=["Average", "Highlighted"],
                y=[tahmin_proba[0], tahmin_proba[1]],
                marker=dict(
                    color=["#1f6feb", "#3fb950"],
                    opacity=[0.5 if tahmin == 1 else 1.0, 1.0 if tahmin == 1 else 0.5],
                ),
                text=[f"{v:.1%}" for v in tahmin_proba],
                textposition="outside",
                textfont=dict(color="#c9d1d9"),
            ))
            fig_prob.update_layout(
                height=230,
                title=dict(text="Sınıf Olasılıkları", font=dict(size=13, color="#e6edf3")),
                xaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
                yaxis=dict(tickformat=".0%", range=[0, 1.1],
                           gridcolor="#21262d", linecolor="#30363d"),
                margin=dict(l=5, r=5, t=40, b=5),
                showlegend=False,
                **plotly_theme(),
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        # ── Girdi Özet Tablosu ────────────────────────────────────
        st.markdown('<div class="section-header">Girilen Değerlerin Özeti (Ham Değerler)</div>', unsafe_allow_html=True)

        ozet_satirlar = []
        # Temel slider'lar
        for ozellik, deger in slider_deger.items():
            stats = raw_stats[ozellik]
            ozet_satirlar.append({
                "Özellik":        ozellik,
                "Kaynak":         "✅ Kullanıcı",
                "Girilen Değer":  f"{deger:.2f}",
                "Veri Medyanı":   f"{stats['median']:.2f}",
                "Aralık":         f"{stats['min']:.1f} – {stats['max']:.1f}",
            })
        # Gelişmiş slider'lar
        for ozellik, deger in gelismis_deger.items():
            stats = raw_stats[ozellik]
            ozet_satirlar.append({
                "Özellik":        ozellik,
                "Kaynak":         "⚙️ Gelişmiş",
                "Girilen Değer":  f"{deger:.2f}",
                "Veri Medyanı":   f"{stats['median']:.2f}",
                "Aralık":         f"{stats['min']:.1f} – {stats['max']:.1f}",
            })
        # Mentality
        ozet_satirlar.append({
            "Özellik":        "mentality",
            "Kaynak":         "✅ Kullanıcı",
            "Girilen Değer":  "Hücum (0)" if mentality_deger == 0 else "Defans (1)",
            "Veri Medyanı":   "—",
            "Aralık":         "0 – 1",
        })
        # Medyana bırakılanlar — sayısal özet
        medyan_birakilan = medyan_oge
        ozet_satirlar.append({
            "Özellik":        f"... diğer {medyan_birakilan} özellik (FLAG'lar, position_id vb.)",
            "Kaynak":         "⚙️ Otomatik (Medyan)",
            "Girilen Değer":  "—",
            "Veri Medyanı":   "Kullanıldı",
            "Aralık":         "—",
        })

        st.dataframe(pd.DataFrame(ozet_satirlar), use_container_width=True, hide_index=True)
