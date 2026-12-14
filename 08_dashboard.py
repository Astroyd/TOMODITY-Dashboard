r"""
TOMODITY — Predictive Commodity Intelligence // Satın Alma ve Envanter Karar Destek Sistemi
-------------------------------------------------------------------------------------------
Tasarım Dili: Deep Navy & Brushed Gold Bento Grid Mimari
Renk Paleti: #091224 (Zemin), #0f1c34 (Bento Kart), #e5c158 (Altın), #10b981 (Zümrüt), #ef4444 (Mercan)

Çalıştırmak için:
    & c:\python315\python.exe -m streamlit run 08_dashboard.py
"""

import io
import sqlite3
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. SAYFA YAPILANDIRMASI VE TOMODITY DEEP NAVY & GOLD CSS MİMARİSİ
# ---------------------------------------------------------------------------

LOGO_PATH = Path("assets/tomodity_logo.jpeg")

st.set_page_config(
    page_title="TOMODITY | Predictive Commodity Intelligence",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-main: #091224;                         /* Logo zemin laciverti */
        --bg-card: #0f1c34;                         /* Bento kart laciverti */
        --bg-card-hover: #142544;
        --bg-pill: #182b4d;
        --border-subtle: rgba(212, 175, 55, 0.16);  /* İnce altın kenarlık */
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        --gold: #e5c158;                            /* Fırçalanmış altın vurgu */
        --gold-bg: rgba(229, 193, 88, 0.14);
        --emerald: #10b981;                         /* Pozitif kâr göstergesi */
        --emerald-bg: rgba(16, 185, 129, 0.14);
        --crimson: #ef4444;
        --crimson-bg: rgba(239, 68, 68, 0.14);
        --amber: #f59e0b;
        --blue: #3b82f6;
    }

    /* Ana Sayfa Zemini */
    html, body, .stApp {
        background-color: var(--bg-main) !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* Sol Menü (Tomodity Deep Navy Sidebar) */
    section[data-testid="stSidebar"] {
        background-color: #070e1c !important;
        border-right: 1px solid rgba(212, 175, 55, 0.18) !important;
    }

    .brand-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 4px 2px 14px 2px;
        border-bottom: 1px solid rgba(212, 175, 55, 0.18);
        margin-bottom: 14px;
    }
    .brand-left {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-logo {
        width: 30px;
        height: 30px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .brand-name {
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0.06em;
    }

    /* Sol Menü Radyo Butonları */
    div[role="radiogroup"] {
        gap: 4px !important;
    }
    div[role="radiogroup"] > label {
        background-color: transparent !important;
        border-radius: 10px !important;
        padding: 9px 12px !important;
        transition: all 0.15s ease;
        border: 1px solid transparent !important;
    }
    div[role="radiogroup"] > label:hover {
        background-color: rgba(229, 193, 88, 0.06) !important;
    }
    div[role="radiogroup"] > label[data-checked="true"] {
        background-color: #132340 !important;
        border: 1px solid rgba(229, 193, 88, 0.35) !important;
    }
    div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[role="radiogroup"] label p {
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        color: #e2e8f0 !important;
    }

    .sb-divider {
        font-size: 0.70rem;
        font-weight: 600;
        color: var(--text-muted) !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin: 20px 0 8px 4px;
    }

    /* Üst Başlık ve Sağ Hap Filtreler */
    .top-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 22px;
    }
    .top-title {
        font-size: 1.65rem;
        font-weight: 600;
        color: #ffffff;
        letter-spacing: -0.03em;
        margin: 0;
    }
    .top-pills {
        display: flex;
        gap: 10px;
        align-items: center;
    }
    .top-pill {
        background-color: #0f1c34;
        border: 1px solid rgba(212, 175, 55, 0.22);
        color: #cbd5e1;
        padding: 7px 14px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 500;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .top-pill b {
        color: #e5c158;
        font-weight: 600;
    }

    /* Bento KPI Kartları (Üst 5'li Satır) */
    .bento-kpi {
        background-color: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 18px 20px;
        height: 132px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        margin-bottom: 16px;
    }
    .bento-kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .bento-kpi-label {
        font-size: 0.82rem;
        color: var(--text-secondary);
        font-weight: 400;
    }
    .pill-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 6px;
    }
    .pill-pos {
        background-color: var(--emerald-bg);
        color: var(--emerald);
    }
    .pill-neg {
        background-color: var(--crimson-bg);
        color: var(--crimson);
    }
    .pill-neu {
        background-color: var(--gold-bg);
        color: var(--gold);
    }
    .bento-kpi-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.60rem;
        font-weight: 600;
        color: #ffffff;
        letter-spacing: -0.03em;
        margin: 4px 0;
    }
    .bento-kpi-foot {
        font-size: 0.76rem;
        color: var(--text-muted);
    }

    /* Streamlit Container'larını Bento Karta Dönüştür */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 16px !important;
        padding: 18px 20px !important;
        box-shadow: none !important;
        margin-bottom: 16px !important;
    }

    .bento-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 12px;
    }
    .bento-title {
        font-size: 0.95rem;
        font-weight: 500;
        color: var(--text-secondary);
        margin-bottom: 4px;
    }
    .bento-sub {
        font-size: 0.80rem;
        color: var(--text-muted);
    }
    .bento-big-metrics {
        display: flex;
        gap: 24px;
        align-items: baseline;
    }
    .bento-big-item {
        text-align: right;
    }
    .bento-big-label {
        font-size: 0.75rem;
        color: var(--text-secondary);
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 6px;
        margin-bottom: 2px;
    }
    .dot-green {
        width: 7px; height: 7px; border-radius: 50%; background-color: var(--gold); display: inline-block;
    }
    .dot-gray {
        width: 7px; height: 7px; border-radius: 50%; background-color: #64748b; display: inline-block;
    }
    .bento-big-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.55rem;
        font-weight: 600;
        color: #ffffff;
    }

    /* Dot-Matrix Süreç Görseli */
    .dot-matrix-bar {
        display: flex;
        gap: 5px;
        margin: 22px 0 14px 0;
        align-items: center;
    }
    .dm-dot {
        height: 8px;
        flex: 1;
        border-radius: 999px;
        background-color: #1e293b;
    }
    .dm-dot.active {
        background-color: var(--gold);
        box-shadow: 0 0 8px rgba(229, 193, 88, 0.45);
    }
    .conv-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        padding-top: 8px;
    }
    .conv-item small {
        display: block;
        font-size: 0.74rem;
        color: var(--text-muted);
        margin-bottom: 3px;
    }
    .conv-item span {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.92rem;
        font-weight: 600;
        color: #ffffff;
    }

    /* Yatay Çoklu Kaynak Barı */
    .Mini-stat-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin: 10px 0 18px 0;
    }
    .mini-stat-item small {
        display: block;
        font-size: 0.72rem;
        color: var(--text-muted);
        margin-bottom: 3px;
    }
    .mini-stat-item span {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.95rem;
        font-weight: 600;
        color: #ffffff;
    }
    .stacked-bar {
        display: flex;
        height: 8px;
        border-radius: 999px;
        overflow: hidden;
        gap: 3px;
        margin: 16px 0 18px 0;
    }
    .legend-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 10px 24px;
    }
    .legend-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.80rem;
        color: var(--text-secondary);
    }
    .legend-row b {
        font-family: 'JetBrains Mono', monospace;
        color: #ffffff;
        font-weight: 500;
    }

    /* Minimalist Tablo */
    .clean-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 8px;
    }
    .clean-table th {
        text-align: left;
        font-size: 0.74rem;
        font-weight: 500;
        color: var(--text-muted);
        padding: 8px 4px;
        border-bottom: 1px solid var(--border-subtle);
    }
    .clean-table td {
        font-size: 0.82rem;
        color: #e2e8f0;
        padding: 12px 4px;
        border-bottom: 1px dashed rgba(212, 175, 55, 0.12);
    }
    .clean-table td.num, .clean-table th.num {
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
    }
</style>
""", unsafe_allow_html=True)

DB = Path("data/envanter.db")
DIS_CSV = Path("data/dis_degiskenler.csv")
TAHMIN_CSV = Path("data/hibrit_tahmin_sonuc.csv")
SIM_CSV = Path("data/hibrit_simulasyon_sonuc.csv")
HABER_ENDEKS_CSV = Path("data/haber_endeksleri.csv")
CANLI_HABER_CSV = Path("data/canli_haberler.csv")

ADLAR = {"pamuk": "Pamuk", "aluminyum": "Alüminyum", "bakir": "Bakır"}

MODEL_KATALOGU = {
    "pls_makro": {
        "ad": "PLS Makro & Mikroyapı Faktör Modeli",
        "kisa_ad": "pls_makro (Toplam Kâr Şampiyonu)",
        "mimari": "Partial Least Squares (2 Gizli Faktör)",
        "amac": "Alüminyum + Bakır + Pamuk sepetinde en yüksek toplam net kâr (+$138,324).",
    },
    "auto_pilot": {
        "ad": "Auto-Pilot Meta-Router (Top-2 Uzman)",
        "kisa_ad": "auto_pilot (3 Emtiada Pozitif)",
        "mimari": "Sızıntısız Walk-Forward Top-2 Yönlendirici",
        "amac": "Her emtiada en iyi 2 modeli otomatik seçer (+$69,651, min zarar -$3,289).",
    },
    "super_hibrit": {
        "ad": "Süper Hibrit (Ters-MSE Üst Topluluk)",
        "kisa_ad": "super_hibrit (Tahmin İsabeti Şampiyonu)",
        "mimari": "Ters-MSE (PLS + Sayısal + Haber)",
        "amac": "En düşük ortalama hata oranı ve Alüminyumda maksimum kâr (+$64,944).",
    },
    "quant_yon_hibrit": {
        "ad": "MIDAS Makro & İkame Hibrit",
        "kisa_ad": "quant_yon_hibrit (Pamuk & Genel)",
        "mimari": "Huber + TSS-RidgeCV + COT",
        "amac": "Dengeli çoklu emtia performansı (+$55,101).",
    },
    "hibrit_ensemble": {
        "ad": "Kantitatif Formül + ML Topluluğu",
        "kisa_ad": "hibrit_ensemble (9/9 Sıfır Zarar)",
        "mimari": "Ters-MSE Uzman Formüller + RidgeCV",
        "amac": "9 senaryonun tamamında sıfır zarar garantisi (+$36,440).",
    },
    "ridge_dis": {
        "ad": "Dış Değişkenli Ridge Regresyon",
        "kisa_ad": "ridge_dis (Makro & İkame)",
        "mimari": "L2 Regresyon + TimeSeriesSplit",
        "amac": "Üretim girdileri ve ikame maliyetleriyle optimizasyon (+$12,984).",
    },
    "haber_hibrit": {
        "ad": "Çok Modlu Haber + Sayısal Hibrit",
        "kisa_ad": "haber_hibrit (Haber Odaklı)",
        "mimari": "Ters-MSE FRED Haber + Sayısal",
        "amac": "FRED haber belirsizliği (EPU/EMV) entegreli tahmin.",
    },
    "mr_maliyet": {
        "ad": "Maliyet Düzeltilmiş Ortalamaya Dönüş",
        "kisa_ad": "mr_maliyet (10Y Denge)",
        "mimari": "OLS + Üretim Maliyeti Marjı",
        "amac": "Uzun vadeli kontratlarda aşırı ucuz/pahalı bölgeleri yakalamak.",
    },
    "ar1_working": {
        "ad": "Working Etkisi Referans Modeli",
        "kisa_ad": "ar1_working (Baz Referans)",
        "mimari": "Lag-1 Autoregression",
        "amac": "Aylık ortalama alma (Working, 1960) etkisini ölçen kontrol modeli.",
    },
}

MALIYET_SEPETI = {
    "pamuk": {"petrol_brent": 0.35, "soya": 0.25, "misir": 0.20, "ure": 0.20},
    "aluminyum": {"dogalgaz_ab": 0.30, "komur": 0.30, "petrol_brent": 0.20, "bakir": 0.20},
    "bakir": {"petrol_brent": 0.40, "dogalgaz_ab": 0.30, "komur": 0.30},
}

ARZ_SOKU_POZITIF_KELIMELER = [
    "drought", "shortage", "deficit", "ban", "sanctions", "war", "strike", "curb",
    "cut", "tariff", "disruption", "rally", "surge", "jump", "soar", "high", "tight",
    "frost", "flood", "decline in output", "smelter closure", "low inventory"
]
BOLLUK_NEGATIF_KELIMELER = [
    "surplus", "bumper", "record harvest", "glut", "slump", "recession", "drop",
    "fall", "plunge", "weak demand", "slowdown", "ample", "oversupply", "low price"
]
RSS_SORGULARI = {
    "pamuk": "cotton+price+harvest+textile+commodities",
    "aluminyum": "aluminum+price+LME+smelter+commodities",
    "bakir": "copper+price+LME+mining+commodities",
}


def bento_kpi(baslik: str, deger: str, rozet: str, alt_metin: str, tip: str = "pos"):
    p_sinif = {"pos": "pill-pos", "neg": "pill-neg", "neu": "pill-neu"}.get(tip, "pill-neu")
    st.markdown(
        f"""<div class="bento-kpi">
            <div class="bento-kpi-top">
                <span class="bento-kpi-label">{baslik}</span>
                <span class="pill-badge {p_sinif}">{rozet}</span>
            </div>
            <div class="bento-kpi-val">{deger}</div>
            <div class="bento-kpi-foot">{alt_metin}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def dark_plotly_duzeni(fig: go.Figure, yukseklik: int = 260, legend_goster: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=yukseklik,
        showlegend=legend_goster,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=11, color="#94a3b8"),
        margin=dict(l=4, r=4, t=8, b=4),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#132340", bordercolor="rgba(229,193,88,0.25)", font=dict(color="#ffffff", family="JetBrains Mono")),
        xaxis=dict(
            showgrid=False, zeroline=False,
            linecolor="rgba(212,175,55,0.12)",
            tickfont=dict(family="Inter, sans-serif", size=10, color="#64748b"),
            title="",
        ),
        yaxis=dict(
            showgrid=True, gridcolor="rgba(212,175,55,0.08)", griddash="dot", zeroline=False,
            linecolor="rgba(212,175,55,0.12)",
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#64748b"),
            title="",
        ),
    )
    if legend_goster:
        fig.update_layout(
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                font=dict(size=10, color="#94a3b8"), bgcolor="rgba(0,0,0,0)",
            )
        )
    return fig


@st.cache_data
def verileri_yukle():
    if not DB.exists():
        st.error("HATA: data/envanter.db bulunamadı. Önce 03, 18 ve 17 numaralı scriptleri çalıştırın.")
        st.stop()

    with sqlite3.connect(DB) as con:
        ham = pd.read_sql("SELECT * FROM hammadde", con).set_index("id")
        fiyat = pd.read_sql("SELECT * FROM fiyat ORDER BY tarih", con, parse_dates=["tarih"])
        tuketim = pd.read_sql("SELECT * FROM tuketim ORDER BY tarih", con, parse_dates=["tarih"])
        tahmin = pd.read_sql("SELECT * FROM tahmin ORDER BY tarih", con, parse_dates=["tarih"])
        sim_stok = pd.read_sql("SELECT * FROM sim_stok ORDER BY tarih", con, parse_dates=["tarih"])
        sim_siparis = pd.read_sql("SELECT * FROM sim_siparis ORDER BY tarih", con, parse_dates=["tarih"])

    dis_df = pd.read_csv(DIS_CSV, parse_dates=["tarih"], index_col="tarih") if DIS_CSV.exists() else pd.DataFrame()
    tah_ozet = pd.read_csv(TAHMIN_CSV) if TAHMIN_CSV.exists() else pd.DataFrame()
    sim_ozet = pd.read_csv(SIM_CSV) if SIM_CSV.exists() else pd.DataFrame()
    haber_endeks = pd.read_csv(HABER_ENDEKS_CSV, parse_dates=["tarih"], index_col="tarih") if HABER_ENDEKS_CSV.exists() else pd.DataFrame()
    canli_haber = pd.read_csv(CANLI_HABER_CSV) if CANLI_HABER_CSV.exists() else pd.DataFrame()
    return ham, fiyat, tuketim, tahmin, sim_stok, sim_siparis, dis_df, tah_ozet, sim_ozet, haber_endeks, canli_haber


@st.cache_resource
def finbert_pipeline_yukle():
    try:
        from transformers import pipeline
        return pipeline("sentiment-analysis", model="ProsusAI/finbert", truncation=True, max_length=128)
    except Exception:
        return None


def canli_rss_yenile() -> pd.DataFrame:
    nlp = finbert_pipeline_yukle()
    satirlar = []
    for hid, q in RSS_SORGULARI.items():
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            items = root.findall(".//item")[:15]
            basliklar = [it.findtext("title", default="").strip() for it in items]
            fb_sonuclar = nlp(basliklar) if (nlp is not None and basliklar) else [None] * len(items)

            for it, res in zip(items, fb_sonuclar):
                title = it.findtext("title", default="").strip()
                pub_date = it.findtext("pubDate", default="").strip()
                link = it.findtext("link", default="").strip()
                metin = title.lower()
                arz_soku = any(k in metin for k in ARZ_SOKU_POZITIF_KELIMELER)

                if res is not None:
                    etiket_fb = res["label"].lower()
                    guven = float(res["score"])
                    if arz_soku:
                        skor, etiket = round(min(1.0, 0.45 + 0.55 * guven), 3), "Arz Riski (+)"
                    elif etiket_fb == "positive":
                        skor, etiket = round(guven * 0.85, 3), "Yükseliş Eğilimi (+)"
                    elif etiket_fb == "negative":
                        skor, etiket = round(-guven * 0.85, 3), "Düşüş / Zayıf Talep (-)"
                    else:
                        skor, etiket = 0.0, "Dengeli"
                else:
                    etiket_fb, guven = "sozluk", 0.0
                    poz = sum(1 for k in ARZ_SOKU_POZITIF_KELIMELER if k in metin)
                    neg = sum(1 for k in BOLLUK_NEGATIF_KELIMELER if k in metin)
                    net = poz - neg
                    skor = float(np.clip(net * 0.5, -1.0, 1.0)) if net != 0 else 0.0
                    etiket = "Arz Riski (+)" if net > 0 else ("Bolluk (-)" if net < 0 else "Dengeli")

                satirlar.append(dict(
                    hammadde_id=hid, tarih=pub_date, baslik=title,
                    finbert_duygu=etiket_fb, finbert_guven=round(guven, 3),
                    fiyat_baski_skoru=skor, etki_etiketi=etiket, link=link
                ))
        except Exception:
            pass
    df_yeni = pd.DataFrame(satirlar)
    if not df_yeni.empty:
        df_yeni.to_csv(CANLI_HABER_CSV, index=False)
    return df_yeni


def envanter_tablosu_uret(ham, fiyat, tuketim, s_carpan=5.0, z_skor_hizmet=1.65):
    satirlar = []
    for hid in ham.index:
        p = ham.loc[hid]
        tuk = tuketim[tuketim["hammadde_id"] == hid]["miktar_ton"]
        fiy = fiyat[fiyat["hammadde_id"] == hid]["fiyat_usd_ton"]
        if tuk.empty or fiy.empty:
            continue

        d_ay, sigma_ay = float(tuk.mean()), float(tuk.std())
        d_yil = d_ay * 12.0
        f_son12 = float(fiy.iloc[-12:].mean())
        f_guncel = float(fiy.iloc[-1])
        S_eff = float(p["siparis_maliyeti"]) * s_carpan
        h_oran = float(p["tutma_orani"])
        h_usd = h_oran * f_son12
        L = int(p["tedarik_suresi_ay"])

        eoq = np.sqrt(2 * d_yil * S_eff / h_usd)
        ss = z_skor_hizmet * sigma_ay * np.sqrt(L)
        rop = d_ay * L + ss

        satirlar.append(dict(
            id=hid,
            hammadde=ADLAR.get(hid, p["ad"]),
            aylik_talep_ton=round(d_ay, 1),
            talep_std_ton=round(sigma_ay, 1),
            guncel_fiyat_usd=round(f_guncel, 1),
            ort_fiyat_usd=round(f_son12, 1),
            yillik_harcama_usd=round(d_yil * f_son12, 0),
            siparis_maliyeti_usd=round(S_eff, 0),
            tutma_orani_pct=round(h_oran * 100, 1),
            tedarik_suresi_ay=L,
            EOQ_ton=round(eoq, 1),
            guvenlik_stogu_ton=round(ss, 1),
            ROP_ton=round(rop, 1),
            yillik_siparis_sayisi=round(d_yil / eoq, 1),
        ))
    df = pd.DataFrame(satirlar).sort_values("yillik_harcama_usd", ascending=False).reset_index(drop=True)
    pay = df["yillik_harcama_usd"].cumsum() / df["yillik_harcama_usd"].sum()
    onceki = pay.shift(fill_value=0)
    df["ABC"] = np.where(onceki < 0.80, "A", np.where(onceki < 0.95, "B", "C"))
    df["butce_payi_pct"] = (df["yillik_harcama_usd"] / df["yillik_harcama_usd"].sum() * 100).round(1)
    return df.set_index("id")


def canli_vol_freni_hesapla(fiyat_df: pd.DataFrame, hid: str) -> tuple[float, float, float, str]:
    s_fiy = fiyat_df[fiyat_df["hammadde_id"] == hid].set_index("tarih")["fiyat_usd_ton"].sort_index()
    r1 = np.log(s_fiy).diff(1)
    vol_12 = r1.rolling(12, min_periods=6).std()
    vol_med_120 = vol_12.shift(1).rolling(120, min_periods=36).median()

    v_now = float(vol_12.iloc[-1]) if not vol_12.empty else 0.04
    v_ref = float(vol_med_120.iloc[-1]) if not vol_med_120.empty else 0.04
    oran = np.clip(v_ref / max(v_now, 1e-4), 0.0, 1.0)
    if v_now <= v_ref:
        return 1.0, v_now, v_ref, "Düşük Volatilite"
    fren = float(np.clip(oran ** 2, 0.10, 1.0))
    return fren, v_now, v_ref, f"Yüksek Volatilite (%{fren*100:.0f})"


def canli_faktoru_cozumle(fiyat_df: pd.DataFrame, dis_df: pd.DataFrame, haber_df: pd.DataFrame, hid: str) -> dict:
    s_fiy = fiyat_df[fiyat_df["hammadde_id"] == hid].set_index("tarih")["fiyat_usd_ton"].sort_index()
    lp = np.log(s_fiy)
    r1 = lp.diff()
    vol12 = r1.rolling(12, min_periods=6).std().clip(lower=0.01)

    ma60 = lp.rolling(60, min_periods=24).mean()
    sd60 = lp.rolling(60, min_periods=24).std().clip(lower=0.02)
    ma120 = lp.rolling(120, min_periods=36).mean()
    sd120 = lp.rolling(120, min_periods=36).std().clip(lower=0.02)

    mr120_z = float(-((lp - ma120) / sd120).clip(-3.0, 3.0).iloc[-1])

    sepet = MALIYET_SEPETI.get(hid, {})
    maliyet_z_serisi = pd.Series(0.0, index=lp.index)
    if not dis_df.empty:
        mevcut = {k: w for k, w in sepet.items() if k in dis_df.columns}
        top_w = sum(mevcut.values()) if mevcut else 1.0
        for k, w in mevcut.items():
            x = np.log(dis_df[k].reindex(lp.index)).ffill()
            mu = x.rolling(60, min_periods=24).mean()
            sd = x.rolling(60, min_periods=24).std().replace(0, np.nan)
            maliyet_z_serisi += (w / top_w) * ((x - mu) / sd).fillna(0.0)

    fiyat_z = float(((lp - ma60) / sd60).fillna(0.0).iloc[-1])
    cost_spread_z = float(np.clip(maliyet_z_serisi.iloc[-1] - fiyat_z, -3.0, 3.0))

    ikame_z = 0.0
    if not dis_df.empty:
        if hid == "aluminyum" and "bakir" in dis_df.columns:
            r_ser = np.log(dis_df["bakir"].reindex(lp.index) / s_fiy).ffill()
        elif hid == "bakir" and "petrol_brent" in dis_df.columns:
            r_ser = np.log(s_fiy / dis_df["petrol_brent"].reindex(lp.index)).ffill()
        elif hid == "pamuk" and "petrol_brent" in dis_df.columns:
            r_ser = np.log(s_fiy / dis_df["petrol_brent"].reindex(lp.index)).ffill()
        else:
            r_ser = pd.Series(0.0, index=lp.index)
        mu_r = r_ser.rolling(60, min_periods=24).mean()
        sd_r = r_ser.rolling(60, min_periods=24).std().replace(0, np.nan)
        ikame_z = float(((r_ser - mu_r) / sd_r).clip(-3.0, 3.0).fillna(0.0).iloc[-1])

    vol_macd = float(((lp.rolling(3).mean() - lp.rolling(12).mean()) / (vol12 * np.sqrt(6))).clip(-3.0, 3.0).iloc[-1])

    haber_z = 0.0
    if not haber_df.empty and "epu_haber_endeksi_z" in haber_df.columns:
        s_h = haber_df["epu_haber_endeksi_z"].dropna()
        if not s_h.empty:
            haber_z = float(s_h.iloc[-1])

    return {
        "Maliyet Marjı": round(cost_spread_z, 2),
        "İkame Rasyosu": round(ikame_z, 2),
        "10Y Ortalamaya Dönüş": round(mr120_z, 2),
        "Trend (Vol-MACD)": round(vol_macd, 2),
        "Haber Belirsizliği": round(haber_z, 2),
    }


def excel_rapor_uret(
    m_bilgi, secili_model, s_carpan, mevcut_stok, ai_eoq, ai_rop,
    hedef_fiyat_3ay, beklenen_3ay_pct, rejim_etiketi,
    sim_tasarruf_usd, sim_tasarruf_pct, sim_hizmet,
    env_tablo, sim_alt, canli_haber, secili_hid
) -> bytes:
    buf = io.BytesIO()
    siparis_durum = "SİPARİŞ VER" if mevcut_stok <= ai_rop else "BEKLEMEDE"
    onerilen_ton = max(ai_eoq, ai_rop - mevcut_stok + ai_eoq * 0.5) if mevcut_stok <= ai_rop else 0.0

    ozet_df = pd.DataFrame([
        {"Metrik": "Rapor Tarihi", "Değer": datetime.now().strftime("%Y-%m-%d %H:%M")},
        {"Metrik": "Seçili Hammadde", "Değer": f"{m_bilgi['hammadde']} (Sınıf {m_bilgi['ABC']})"},
        {"Metrik": "Aktif Tahmin Modeli", "Değer": secili_model},
        {"Metrik": "Lojistik Çarpanı (S)", "Değer": f"{s_carpan}x (${m_bilgi['siparis_maliyeti_usd']:,.0f})"},
        {"Metrik": "Piyasa Rejimi", "Değer": rejim_etiketi},
        {"Metrik": "Güncel Spot Fiyat ($/Ton)", "Değer": round(float(m_bilgi["guncel_fiyat_usd"]), 2)},
        {"Metrik": "3 Aylık Hedef Fiyat ($/Ton)", "Değer": f"${hedef_fiyat_3ay:,.2f} ({beklenen_3ay_pct:+.2f}%)"},
        {"Metrik": "Mevcut Depo Stoğu (Ton)", "Değer": round(float(mevcut_stok), 1)},
        {"Metrik": "Dinamik Sipariş Eşiği (AI ROP)", "Değer": round(float(ai_rop), 1)},
        {"Metrik": "Dinamik Parti Miktarı (AI EOQ)", "Değer": round(float(ai_eoq), 1)},
        {"Metrik": "Karar / Aksiyon", "Değer": f"{siparis_durum} ({onerilen_ton:,.1f} Ton)"},
        {"Metrik": "2020-2024 Net Tasarruf ($)", "Değer": f"${sim_tasarruf_usd:+,.0f} ({sim_tasarruf_pct:+.2f}%)"},
        {"Metrik": "Gerçekleşen Hizmet Düzeyi (%)", "Değer": f"%{sim_hizmet:.2f}"},
    ])

    ch_sub = (
        canli_haber[canli_haber["hammadde_id"] == secili_hid].copy()
        if (not canli_haber.empty and "hammadde_id" in canli_haber.columns)
        else pd.DataFrame()
    )

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        ozet_df.to_excel(writer, sheet_name="Yonetici_Ozeti", index=False)
        env_tablo.reset_index(drop=True).to_excel(writer, sheet_name="ABC_Envanter", index=False)
        if not sim_alt.empty:
            sim_alt.to_excel(writer, sheet_name="Simulasyon_Kiyas", index=False)
        if not ch_sub.empty:
            ch_sub.to_excel(writer, sheet_name="FinBERT_Haberler", index=False)

        for ws in writer.sheets.values():
            for col in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 52)

    return buf.getvalue()


def yonetici_ozeti_html_uret(
    m_bilgi, secili_model, s_carpan, mevcut_stok, ai_eoq, ai_rop,
    klasik_eoq, klasik_rop, hedef_fiyat_3ay, beklenen_3ay_pct,
    rejim_etiketi, sim_tasarruf_usd, sim_tasarruf_pct, sim_hizmet,
    sim_alt, canli_haber, secili_hid
) -> bytes:
    tarih_str = datetime.now().strftime("%d.%m.%Y %H:%M")
    siparis_durum = "SİPARİŞ VER" if mevcut_stok <= ai_rop else "BEKLEMEDE"
    onerilen_ton = max(ai_eoq, ai_rop - mevcut_stok + ai_eoq * 0.5) if mevcut_stok <= ai_rop else 0.0
    aksiyon_renk = "#059669" if mevcut_stok <= ai_rop else "#4b5563"

    sim_satirlar = ""
    if not sim_alt.empty:
        s_tab = sim_alt[~sim_alt["politika"].isin(["mukemmel", "sabit_aralik"])].sort_values("tasarruf_usd", ascending=False).head(6)
        for _, r in s_tab.iterrows():
            val = float(r["tasarruf_usd"])
            renk = "#059669" if val >= 0 else "#dc2626"
            sim_satirlar += (
                f"<tr><td><b>{r['politika']}</b></td>"
                f"<td style='text-align:right'>{r['kalib_beta']:.2f}</td>"
                f"<td style='text-align:right'>{r['yillik_siparis']:.1f}</td>"
                f"<td style='text-align:right'>%{float(r['hizmet_duzeyi'])*100:.2f}</td>"
                f"<td style='text-align:right;color:{renk};font-weight:700'>${val:+,.0f}</td></tr>"
            )

    haber_satirlar = ""
    if not canli_haber.empty and "hammadde_id" in canli_haber.columns:
        ch_sub = canli_haber[canli_haber["hammadde_id"] == secili_hid].head(5)
        for _, r in ch_sub.iterrows():
            skor = float(r.get("fiyat_baski_skoru", 0.0))
            haber_satirlar += (
                f"<tr><td>{r.get('baslik', '')}</td>"
                f"<td style='text-align:center'>{r.get('etki_etiketi', '')}</td>"
                f"<td style='text-align:right;font-weight:600'>{skor:+.3f}</td></tr>"
            )

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>TOMODITY Yönetici Raporu — {m_bilgi['hammadde']}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; color: #111827; margin: 36px auto; max-width: 900px; line-height: 1.5; }}
  .head {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #091224; padding-bottom: 14px; margin-bottom: 24px; }}
  .head h1 {{ margin: 0; font-size: 22px; letter-spacing: -0.02em; color: #091224; }}
  .head small {{ color: #6b7280; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px; background: #f9fafb; }}
  .kpi label {{ display: block; font-size: 11px; color: #6b7280; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi strong {{ display: block; font-size: 20px; margin-top: 4px; color: #111827; }}
  .kpi span {{ font-size: 12px; color: #4b5563; }}
  .aksiyon {{ border-left: 4px solid {aksiyon_renk}; background: #f3f4f6; padding: 14px 18px; border-radius: 6px; margin-bottom: 24px; }}
  h2 {{ font-size: 15px; margin: 22px 0 10px 0; color: #091224; border-bottom: 1px solid #e5e7eb; padding-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 8px; border-bottom: 1px solid #e5e7eb; text-align: left; }}
  th {{ background: #f9fafb; color: #4b5563; font-size: 12px; }}
  .foot {{ margin-top: 30px; font-size: 11px; color: #9ca3af; text-align: center; border-top: 1px solid #e5e7eb; padding-top: 10px; }}
  @media print {{ body {{ margin: 12px; }} }}
</style>
</head>
<body>
  <div class="head">
    <div>
      <h1>TOMODITY — Satın Alma ve Envanter Yönetici Raporu</h1>
      <small>Hammadde: <b>{m_bilgi['hammadde']} (Sınıf {m_bilgi['ABC']})</b> &bull; Model: <b>{secili_model}</b> &bull; Lojistik: <b>{s_carpan}x</b></small>
    </div>
    <small>Oluşturulma: {tarih_str}</small>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><label>Güncel Spot Fiyat</label><strong>${m_bilgi['guncel_fiyat_usd']:,.1f}/T</strong><span>12A Ort: ${m_bilgi['ort_fiyat_usd']:,.1f}</span></div>
    <div class="kpi"><label>3 Aylık Hedef Fiyat</label><strong>${hedef_fiyat_3ay:,.1f}/T</strong><span>Beklenti: {beklenen_3ay_pct:+.2f}%</span></div>
    <div class="kpi"><label>2020-2024 Net Kâr</label><strong>${sim_tasarruf_usd:+,.0f}</strong><span>Klasik EOQ'ya göre {sim_tasarruf_pct:+.2f}%</span></div>
    <div class="kpi"><label>Hizmet Düzeyi</label><strong>%{sim_hizmet:.2f}</strong><span>Rejim: {rejim_etiketi}</span></div>
  </div>

  <div class="aksiyon">
    <b>Operasyonel Karar ({siparis_durum}):</b> Mevcut stok <b>{mevcut_stok:,.1f} Ton</b>, dinamik sipariş eşiği (AI ROP) <b>{ai_rop:,.1f} Ton</b> (Klasik: {klasik_rop:,.1f} T) ve optimize parti miktarı (AI EOQ) <b>{ai_eoq:,.1f} Ton</b> (Klasik: {klasik_eoq:,.1f} T). Önerilen acil sipariş miktarı: <b>{onerilen_ton:,.1f} Ton</b>.
  </div>

  <h2>Politika Performans Karşılaştırması ({m_bilgi['hammadde']}, {s_carpan}x Lojistik)</h2>
  <table>
    <thead><tr><th>Model</th><th style="text-align:right">Beta</th><th style="text-align:right">Yıllık Sipariş</th><th style="text-align:right">Hizmet Düzeyi</th><th style="text-align:right">Net Tasarruf</th></tr></thead>
    <tbody>{sim_satirlar}</tbody>
  </table>

  <h2>Güncel Piyasa Haberleri (FinBERT Duygu Analizi)</h2>
  <table>
    <thead><tr><th>Haber Başlığı</th><th style="text-align:center">Etki</th><th style="text-align:right">Baskı Skoru</th></tr></thead>
    <tbody>{haber_satirlar if haber_satirlar else "<tr><td colspan='3'>Güncel haber kaydı bulunamadı.</td></tr>"}</tbody>
  </table>

  <div class="foot">TOMODITY Predictive Commodity Intelligence tarafından otomatik üretilmiştir. Tarayıcıdan Ctrl+P ile PDF olarak kaydedebilirsiniz.</div>
</body>
</html>"""
    return html.encode("utf-8")


def main():
    ham, fiyat, tuketim, tahmin, sim_stok, sim_siparis, dis_df, tah_ozet, sim_ozet, haber_endeks, canli_haber = verileri_yukle()

    # =========================================================================
    # SOL NAVİGASYON VE KONTROL MENÜSÜ (TOMODITY DEEP NAVY SIDEBAR)
    # =========================================================================
    if LOGO_PATH.exists():
        st.sidebar.image(str(LOGO_PATH), use_container_width=True)
        st.sidebar.markdown(
            '<div style="border-bottom: 1px solid rgba(212,175,55,0.18); margin: 8px 0 14px 0;"></div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            """<div class="brand-header">
                <div class="brand-left">
                    <div class="brand-logo" style="background:linear-gradient(135deg,#e5c158,#b8860b); color:#091224 !important;">T</div>
                    <span class="brand-name" style="color:#e5c158 !important;">TOMODITY</span>
                </div>
            </div>""",
            unsafe_allow_html=True,
        )

    sayfa = st.sidebar.radio(
        "Menü",
        options=[
            "Genel Metrikler",
            "Bütçe Simülatörü",
            "Haber & Duygu Analizi",
            "Fiyat Tahminleri",
            "Envanter & Backtest",
            "İstatistiksel Denetim",
            "ABC Analizi & Rapor",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown('<div class="sb-divider">Filtreler & Kalibrasyon</div>', unsafe_allow_html=True)

    secili_hid = st.sidebar.selectbox(
        "Hammadde",
        options=list(ADLAR.keys()),
        format_func=lambda x: ADLAR[x],
    )

    mevcut_modeller = [m for m in MODEL_KATALOGU.keys() if m in tahmin["model"].unique()]
    secili_model = st.sidebar.selectbox(
        "Tahmin Modeli",
        options=mevcut_modeller,
        format_func=lambda x: MODEL_KATALOGU[x]["kisa_ad"],
        index=0,
    )

    s_carpan = st.sidebar.select_slider(
        "Lojistik Maliyet Çarpanı (S)",
        options=[1, 5, 10],
        value=5,
    )

    hizmet_secim = st.sidebar.select_slider(
        "Hedef Hizmet Düzeyi",
        options=["%90 (Z=1.28)", "%95 (Z=1.65)", "%99 (Z=2.33)"],
        value="%95 (Z=1.65)",
    )
    z_degeri = {"%90 (Z=1.28)": 1.28, "%95 (Z=1.65)": 1.65, "%99 (Z=2.33)": 2.33}[hizmet_secim]

    env_tablo = envanter_tablosu_uret(ham, fiyat, tuketim, s_carpan=float(s_carpan), z_skor_hizmet=z_degeri)
    m_bilgi = env_tablo.loc[secili_hid]

    mevcut_stok = st.sidebar.number_input(
        f"Mevcut {m_bilgi['hammadde']} Stoğu (Ton)",
        min_value=0.0,
        max_value=float(round(m_bilgi["ROP_ton"] * 3.0, 0)),
        value=float(round(m_bilgi["ROP_ton"] * 0.90, 1)),
        step=5.0,
    )

    varsayilan_beta = 0.25
    if not sim_ozet.empty and "kalib_beta" in sim_ozet.columns:
        b_satir = sim_ozet[
            (sim_ozet["S_carpani"] == s_carpan)
            & (sim_ozet["hammadde"] == secili_hid)
            & (sim_ozet["politika"] == secili_model)
        ]
        if not b_satir.empty and float(b_satir["kalib_beta"].iloc[0]) > 0:
            varsayilan_beta = float(b_satir["kalib_beta"].iloc[0])

    beta_agresiflik = st.sidebar.slider(
        "Spekülatif Esneklik (Beta)",
        min_value=0.00,
        max_value=0.55,
        value=varsayilan_beta,
        step=0.05,
    )

    # =========================================================================
    # CANLI HESAPLAMALAR
    # =========================================================================
    tah_h1 = tahmin[(tahmin["hammadde_id"] == secili_hid) & (tahmin["model"] == secili_model) & (tahmin["ufuk"] == 1)]
    tah_h3 = tahmin[(tahmin["hammadde_id"] == secili_hid) & (tahmin["model"] == secili_model) & (tahmin["ufuk"] == 3)]
    tah_h6 = tahmin[(tahmin["hammadde_id"] == secili_hid) & (tahmin["model"] == secili_model) & (tahmin["ufuk"] == 6)]

    son_dlog1 = float(tah_h1.iloc[-1]["tahmin_log_degisim"]) if not tah_h1.empty else 0.0
    son_dlog3 = float(tah_h3.iloc[-1]["tahmin_log_degisim"]) if not tah_h3.empty else 0.0
    son_dlog6 = float(tah_h6.iloc[-1]["tahmin_log_degisim"]) if not tah_h6.empty else 0.0
    std_dlog3 = float(tah_h3["tahmin_log_degisim"].std()) if len(tah_h3) > 12 else 0.03

    vol_fren, v_now, v_ref, rejim_etiketi = canli_vol_freni_hesapla(fiyat, secili_hid)

    bilesik_beklenti = 0.15 * son_dlog1 + 0.50 * (son_dlog3 / 3.0) + 0.35 * (son_dlog6 / 6.0)
    z_ham = float(np.clip(bilesik_beklenti / max(std_dlog3 / 3.0, 0.005), -3.0, 3.0))
    z_sinyal = z_ham * vol_fren
    w_agirlik = float(np.tanh(1.0 * z_sinyal))

    klasik_eoq = float(m_bilgi["EOQ_ton"])
    klasik_rop = float(m_bilgi["ROP_ton"])
    d_aylik = float(m_bilgi["aylik_talep_ton"])

    ai_rop = klasik_rop + (beta_agresiflik * w_agirlik) * d_aylik
    ai_eoq = klasik_eoq * (1.0 + beta_agresiflik * w_agirlik)

    beklenen_3ay_pct = (np.exp(son_dlog3) - 1.0) * 100.0
    hedef_fiyat_3ay = m_bilgi["guncel_fiyat_usd"] * np.exp(son_dlog3)
    fiyat_fark_12a_pct = ((m_bilgi["guncel_fiyat_usd"] / m_bilgi["ort_fiyat_usd"]) - 1.0) * 100.0
    eoq_degisim_pct = ((ai_eoq / klasik_eoq) - 1.0) * 100.0
    rop_degisim_pct = ((ai_rop / klasik_rop) - 1.0) * 100.0

    sim_alt = sim_ozet[(sim_ozet["S_carpani"] == s_carpan) & (sim_ozet["hammadde"] == secili_hid)].copy()
    secili_sim = sim_alt[sim_alt["politika"] == secili_model]
    sim_tasarruf_usd = float(secili_sim["tasarruf_usd"].iloc[0]) if not secili_sim.empty else 0.0
    sim_tasarruf_pct = -float(secili_sim["rop_eoq_e_gore_pct"].iloc[0]) if not secili_sim.empty else 0.0
    sim_hizmet = float(secili_sim["hizmet_duzeyi"].iloc[0]) * 100.0 if not secili_sim.empty else 99.8

    # =========================================================================
    # ÜST BAR
    # =========================================================================
    st.markdown(
        f"""<div class="top-bar">
            <h1 class="top-title">{sayfa}</h1>
            <div class="top-pills">
                <div class="top-pill">Rejim: <b>{rejim_etiketi}</b></div>
                <div class="top-pill">Lojistik: <b>{s_carpan}x (${m_bilgi['siparis_maliyeti_usd']:,.0f})</b></div>
                <div class="top-pill">Hammadde: <b>{m_bilgi['hammadde']} (Sınıf {m_bilgi['ABC']})</b></div>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

    # =========================================================================
    # SAYFA 1: GENEL METRİKLER
    # =========================================================================
    if sayfa == "Genel Metrikler":
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            bento_kpi(
                baslik="Test Dönemi Net Kâr",
                deger=f"${sim_tasarruf_usd:+,.0f}",
                rozet=f"{sim_tasarruf_pct:+.2f}%",
                alt_metin="Klasik EOQ politikasına göre",
                tip="pos" if sim_tasarruf_usd >= 0 else "neg",
            )
        with k2:
            bento_kpi(
                baslik="Güncel Spot Fiyat",
                deger=f"${m_bilgi['guncel_fiyat_usd']:,.1f}",
                rozet=f"{fiyat_fark_12a_pct:+.1f}%",
                alt_metin=f"12A ortalama: ${m_bilgi['ort_fiyat_usd']:,.1f}/T",
                tip="neg" if fiyat_fark_12a_pct > 0 else "pos",
            )
        with k3:
            bento_kpi(
                baslik="3 Aylık Hedef Fiyat",
                deger=f"${hedef_fiyat_3ay:,.1f}",
                rozet=f"{beklenen_3ay_pct:+.1f}%",
                alt_metin=f"Model: {secili_model}",
                tip="pos" if beklenen_3ay_pct >= 0 else "neg",
            )
        with k4:
            bento_kpi(
                baslik="Optimize Parti (AI EOQ)",
                deger=f"{ai_eoq:,.1f} T",
                rozet=f"{eoq_degisim_pct:+.1f}%",
                alt_metin=f"Klasik EOQ: {klasik_eoq:,.1f} T",
                tip="pos" if eoq_degisim_pct >= 0 else "neu",
            )
        with k5:
            bento_kpi(
                baslik="Sipariş Eşiği (AI ROP)",
                deger=f"{ai_rop:,.1f} T",
                rozet=f"{rop_degisim_pct:+.1f}%",
                alt_metin=f"Mevcut stok: {mevcut_stok:,.1f} T",
                tip="neu",
            )

        orta_sol, orta_sag = st.columns([2.05, 1])

        with orta_sol:
            with st.container(border=True):
                t3_kisa = tahmin[
                    (tahmin["hammadde_id"] == secili_hid)
                    & (tahmin["model"] == secili_model)
                    & (tahmin["ufuk"] == 3)
                ].tail(36)

                st.markdown(
                    f"""<div class="bento-head">
                        <div>
                            <div class="bento-title">Fiyat Yörüngesi ve 3 Aylık Walk-Forward Tahmin</div>
                            <div class="bento-sub">Son 36 aylık gerçekleşen spot fiyat ve sızıntısız model tahmini</div>
                        </div>
                        <div class="bento-big-metrics">
                            <div class="bento-big-item">
                                <div class="bento-big-label"><span class="dot-green"></span>AI Hedef Fiyat</div>
                                <span class="bento-big-val">${hedef_fiyat_3ay:,.1f}</span>
                            </div>
                            <div class="bento-big-item">
                                <div class="bento-big-label"><span class="dot-gray"></span>Spot Fiyat</div>
                                <span class="bento-big-val">${m_bilgi['guncel_fiyat_usd']:,.1f}</span>
                            </div>
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

                fig_main = go.Figure()
                if not t3_kisa.empty:
                    fig_main.add_trace(go.Scatter(
                        x=t3_kisa["hedef_tarih"], y=t3_kisa["tahmin_fiyat"],
                        mode="lines", name="AI Tahmin",
                        line=dict(color="#e5c158", width=2.5, shape="spline"),
                        fill="tozeroy", fillcolor="rgba(229, 193, 88, 0.12)",
                    ))
                    fig_main.add_trace(go.Scatter(
                        x=t3_kisa["hedef_tarih"], y=t3_kisa["gercek_fiyat"],
                        mode="lines", name="Gerçek Fiyat",
                        line=dict(color="#64748b", width=1.8, shape="spline"),
                    ))
                fig_main = dark_plotly_duzeni(fig_main, yukseklik=250, legend_goster=False)
                st.plotly_chart(fig_main, use_container_width=True)

        with orta_sag:
            with st.container(border=True):
                siparis_durum = "SİPARİŞ VER" if mevcut_stok <= ai_rop else "BEKLEMEDE"
                onerilen_ton = max(ai_eoq, ai_rop - mevcut_stok + ai_eoq * 0.5) if mevcut_stok <= ai_rop else 0.0

                st.markdown(
                    f"""<div class="bento-head">
                        <div>
                            <div class="bento-title">Sinyal & Rejim Dönüşümü</div>
                            <div class="bento-sub">Tahmin sinyalinden sipariş emrine geçiş</div>
                        </div>
                        <div class="bento-big-item">
                            <div class="bento-big-label">Rejim Kapasitesi</div>
                            <span class="bento-big-val">%{vol_fren*100:.0f}</span>
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

                aktif_nokta = int(round(vol_fren * 24))
                noktalar_html = "".join(
                    [f'<div class="dm-dot {"active" if i < aktif_nokta else ""}"></div>' for i in range(24)]
                )

                st.markdown(
                    f"""<div style="margin-top: 28px;">
                        <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#94a3b8;">
                            <span>Ham Sinyal</span><span>Rejim Freni</span><span>Beta Ölçeği</span><span>Emir Durumu</span>
                        </div>
                        <div class="dot-matrix-bar">{noktalar_html}</div>
                        <div class="conv-grid">
                            <div class="conv-item"><small>Ham Z-Skor</small><span>{z_ham:+.2f}σ</span></div>
                            <div class="conv-item"><small>Net Sinyal</small><span>{z_sinyal:+.2f}σ</span></div>
                            <div class="conv-item"><small>Kalib. Beta</small><span>{beta_agresiflik:.2f}</span></div>
                            <div class="conv-item"><small>{siparis_durum}</small><span style="color:#e5c158;">{onerilen_ton:,.1f} T</span></div>
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        alt_1, alt_2, alt_3 = st.columns([1, 1.35, 1.25])

        with alt_1:
            with st.container(border=True):
                st.markdown('<div class="bento-title">Hizmet Düzeyi & Stok Sağlığı</div>', unsafe_allow_html=True)

                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=sim_hizmet,
                    number=dict(suffix="%", font=dict(size=28, color="#ffffff", family="JetBrains Mono")),
                    gauge=dict(
                        axis=dict(range=[95, 100], visible=False),
                        bar=dict(color="#e5c158", thickness=0.28),
                        bgcolor="#182b4d",
                        borderwidth=0,
                    ),
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=175, margin=dict(l=16, r=16, t=20, b=10),
                )
                st.plotly_chart(fig_gauge, use_container_width=True)
                st.markdown(
                    f"""<div style="display:flex; justify-content:space-between; font-size:0.80rem; color:#94a3b8; border-top:1px solid rgba(212,175,55,0.14); padding-top:10px;">
                        <span>Güvenlik Stoğu (SS)</span>
                        <b style="color:#ffffff; font-family:'JetBrains Mono';">{m_bilgi['guvenlik_stogu_ton']:,.1f} Ton</b>
                    </div>""",
                    unsafe_allow_html=True,
                )

        with alt_2:
            with st.container(border=True):
                st.markdown('<div class="bento-title">Kantitatif ve Haber Faktör Kaynakları</div>', unsafe_allow_html=True)
                faktorler = canli_faktoru_cozumle(fiyat, dis_df, haber_endeks, secili_hid)
                f_keys = list(faktorler.keys())
                f_vals = list(faktorler.values())

                st.markdown(
                    f"""<div class="Mini-stat-grid">
                        <div class="mini-stat-item"><small>Maliyet Marjı</small><span>{faktorler['Maliyet Marjı']:+.2f}σ</span></div>
                        <div class="mini-stat-item"><small>İkame Rasyo</small><span>{faktorler['İkame Rasyosu']:+.2f}σ</span></div>
                        <div class="mini-stat-item"><small>Trend MACD</small><span>{faktorler['Trend (Vol-MACD)']:+.2f}σ</span></div>
                        <div class="mini-stat-item"><small>Haber EPU</small><span>{faktorler['Haber Belirsizliği']:+.2f}σ</span></div>
                    </div>
                    <div class="stacked-bar">
                        <div style="flex:35; background:#e5c158;"></div>
                        <div style="flex:25; background:#3b82f6;"></div>
                        <div style="flex:20; background:#10b981;"></div>
                        <div style="flex:12; background:#8b5cf6;"></div>
                        <div style="flex:8; background:#ec4899;"></div>
                    </div>
                    <div class="legend-grid">
                        <div class="legend-row"><span><span style="color:#e5c158;">●</span> {f_keys[0]}</span><b>{f_vals[0]:+.2f}</b></div>
                        <div class="legend-row"><span><span style="color:#3b82f6;">●</span> {f_keys[1]}</span><b>{f_vals[1]:+.2f}</b></div>
                        <div class="legend-row"><span><span style="color:#10b981;">●</span> {f_keys[2]}</span><b>{f_vals[2]:+.2f}</b></div>
                        <div class="legend-row"><span><span style="color:#8b5cf6;">●</span> {f_keys[3]}</span><b>{f_vals[3]:+.2f}</b></div>
                        <div class="legend-row"><span><span style="color:#ec4899;">●</span> {f_keys[4]}</span><b>{f_vals[4]:+.2f}</b></div>
                        <div class="legend-row"><span><span style="color:#64748b;">●</span> Oynaklık (12A)</span><b>%{v_now*100:.1f}</b></div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        with alt_3:
            with st.container(border=True):
                st.markdown('<div class="bento-title">Politika Performans Sıralaması</div>', unsafe_allow_html=True)
                if not sim_alt.empty:
                    s_tab = sim_alt[~sim_alt["politika"].isin(["mukemmel", "sabit_aralik"])].sort_values("tasarruf_usd", ascending=False).head(5)
                    satir_html = ""
                    for _, r in s_tab.iterrows():
                        t_val = float(r["tasarruf_usd"])
                        renk_t = "#10b981" if t_val >= 0 else "#ef4444"
                        satir_html += (
                            f"<tr>"
                            f"<td>{r['politika']}</td>"
                            f"<td class='num'>{r['yillik_siparis']:.1f}/yıl</td>"
                            f"<td class='num' style='color:{renk_t}; font-weight:600;'>${t_val:+,.0f}</td>"
                            f"</tr>"
                        )
                    st.markdown(
                        f"""<table class="clean-table">
                            <thead><tr><th>Model</th><th class="num">Sipariş</th><th class="num">Net Kâr</th></tr></thead>
                            <tbody>{satir_html}</tbody>
                        </table>""",
                        unsafe_allow_html=True,
                    )

    # =========================================================================
    # SAYFA 2: BÜTÇE SİMÜLATÖRÜ
    # =========================================================================
    elif sayfa == "Bütçe Simülatörü":
        with st.container(border=True):
            b_col1, b_col2, b_col3 = st.columns([1.2, 1.2, 1])
            with b_col1:
                hazir_olcek = st.selectbox(
                    "İşletme Bütçe Ölçeği",
                    options=[
                        "Özel Sermaye Girişi",
                        "Küçük İşletme ($50,000)",
                        "Orta Ölçekli KOBİ ($100,000)",
                        "Bölgesel Sanayi ($250,000)",
                        "Büyük Fabrika ($1,000,000)",
                        f"Tam Fabrika Ölçeği (${m_bilgi['yillik_harcama_usd']:,.0f})",
                    ],
                    index=2,
                )
                varsayilan_map = {
                    "Özel Sermaye Girişi": 100000.0,
                    "Küçük İşletme ($50,000)": 50000.0,
                    "Orta Ölçekli KOBİ ($100,000)": 100000.0,
                    "Bölgesel Sanayi ($250,000)": 250000.0,
                    "Büyük Fabrika ($1,000,000)": 1000000.0,
                    f"Tam Fabrika Ölçeği (${m_bilgi['yillik_harcama_usd']:,.0f})": float(m_bilgi["yillik_harcama_usd"]),
                }
            with b_col2:
                kullanici_butce_usd = st.number_input(
                    "Satın Alma Bütçeniz ($ USD)",
                    min_value=5000.0, max_value=50000000.0,
                    value=float(varsayilan_map[hazir_olcek]), step=5000.0,
                )
            with b_col3:
                sim_sure_yil = st.selectbox("Projeksiyon Süresi", options=[1, 3, 5], index=0, format_func=lambda y: f"{y} Yıllık Simülasyon")

        f_guncel = float(m_bilgi["guncel_fiyat_usd"])
        f_ort = float(m_bilgi["ort_fiyat_usd"])
        h_oran = float(m_bilgi["tutma_orani_pct"]) / 100.0
        L_ay = int(m_bilgi["tedarik_suresi_ay"])

        olcek_orani = kullanici_butce_usd / max(float(m_bilgi["yillik_harcama_usd"]), 1.0)
        butce_yillik_ton = kullanici_butce_usd / f_ort
        butce_aylik_ton = butce_yillik_ton / 12.0
        butce_aylik_std = float(m_bilgi["talep_std_ton"]) * olcek_orani

        s_butce_uyumlu = float(m_bilgi["siparis_maliyeti_usd"]) * np.clip(np.sqrt(olcek_orani), 0.15, 1.5)
        h_usd_ton = h_oran * f_ort

        butce_klasik_eoq = float(np.sqrt(2.0 * butce_yillik_ton * s_butce_uyumlu / h_usd_ton))
        butce_ss = float(z_degeri * butce_aylik_std * np.sqrt(L_ay))
        butce_klasik_rop = float(butce_aylik_ton * L_ay + butce_ss)

        butce_ai_rop = butce_klasik_rop + (beta_agresiflik * w_agirlik) * butce_aylik_ton
        butce_ai_eoq = butce_klasik_eoq * (1.0 + beta_agresiflik * w_agirlik)

        toplam_donem_butce = kullanici_butce_usd * sim_sure_yil
        butce_net_kar_usd = toplam_donem_butce * (sim_tasarruf_pct / 100.0)
        ekstra_alinabilen_ton = butce_net_kar_usd / f_guncel

        bk1, bk2, bk3, bk4 = st.columns(4)
        with bk1:
            bento_kpi("Toplam Bütçe Hacmi", f"${toplam_donem_butce:,.0f}", f"{sim_sure_yil} Yıl", f"Alım gücü: {butce_yillik_ton * sim_sure_yil:,.1f} Ton", "neu")
        with bk2:
            bento_kpi("Ölçekli Klasik EOQ", f"{butce_klasik_eoq:,.1f} T", "Baz", f"Klasik ROP: {butce_klasik_rop:,.1f} Ton", "neu")
        with bk3:
            bento_kpi("Ölçekli AI EOQ", f"{butce_ai_eoq:,.1f} T", f"{eoq_degisim_pct:+.1f}%", f"Dinamik ROP: {butce_ai_rop:,.1f} Ton", "pos")
        with bk4:
            bento_kpi("Net Nakit Kazancı", f"${butce_net_kar_usd:+,.0f}", f"{sim_tasarruf_pct:+.2f}%", f"{ekstra_alinabilen_ton:+.2f} ton bedelsiz hammadde", "pos" if butce_net_kar_usd >= 0 else "neg")

        bc1, bc2 = st.columns([1.3, 1])
        with bc1:
            with st.container(border=True):
                st.markdown(f'<div class="bento-title">${toplam_donem_butce:,.0f} Bütçede Modellerin Nakit Karşılaştırması</div>', unsafe_allow_html=True)
                if not sim_alt.empty:
                    b_df = sim_alt[sim_alt["politika"] != "mukemmel"].copy()
                    b_df["Model Harcaması ($)"] = (toplam_donem_butce * (1.0 + b_df["rop_eoq_e_gore_pct"] / 100.0)).round(0)
                    b_df["Net Kâr ($)"] = (toplam_donem_butce * (-b_df["rop_eoq_e_gore_pct"] / 100.0)).round(0)
                    b_df["Tonaj Farkı (T)"] = (b_df["Net Kâr ($)"] / f_guncel).round(2)
                    st.dataframe(b_df[["politika", "kalib_beta", "Model Harcaması ($)", "Net Kâr ($)", "Tonaj Farkı (T)", "hizmet_duzeyi"]], use_container_width=True, hide_index=True)
        with bc2:
            with st.container(border=True):
                st.markdown('<div class="bento-title">Modellerin Net Kâr Katkısı ($ USD)</div>', unsafe_allow_html=True)
                if not sim_alt.empty:
                    b_plot = b_df[b_df["politika"] != "rop_eoq"].copy()
                    renk_b = ["#e5c158" if v >= 0 else "#ef4444" for v in b_plot["Net Kâr ($)"]]
                    fig_b = go.Figure(go.Bar(x=b_plot["politika"], y=b_plot["Net Kâr ($)"], marker_color=renk_b, width=0.45))
                    fig_b = dark_plotly_duzeni(fig_b, yukseklik=260)
                    st.plotly_chart(fig_b, use_container_width=True)

    # =========================================================================
    # SAYFA 3: HABER & DUYGU ANALİZİ
    # =========================================================================
    elif sayfa == "Haber & Duygu Analizi":
        ch_sub = canli_haber[canli_haber["hammadde_id"] == secili_hid].copy() if (not canli_haber.empty and "hammadde_id" in canli_haber.columns) else pd.DataFrame()
        ort_baski = float(ch_sub["fiyat_baski_skoru"].mean()) if not ch_sub.empty else 0.0
        arz_poz = int((ch_sub["fiyat_baski_skoru"] > 0).sum()) if not ch_sub.empty else 0
        bol_neg = int((ch_sub["fiyat_baski_skoru"] < 0).sum()) if not ch_sub.empty else 0
        epu_son = float(haber_endeks["epu_haber_endeksi_z"].dropna().iloc[-1]) if (not haber_endeks.empty and "epu_haber_endeksi_z" in haber_endeks.columns) else 0.0
        tic_son = float(haber_endeks["ticaret_haber_vol_z"].dropna().iloc[-1]) if (not haber_endeks.empty and "ticaret_haber_vol_z" in haber_endeks.columns) else 0.0

        hk1, hk2, hk3, hk4 = st.columns(4)
        ort_guven = float(ch_sub["finbert_guven"].mean()) * 100.0 if (not ch_sub.empty and "finbert_guven" in ch_sub.columns) else 0.0
        with hk1:
            bento_kpi("Canlı Haber Baskı Skoru", f"{ort_baski:+.3f}", f"FinBERT %{ort_guven:.0f}", f"{len(ch_sub)} güncel haber başlığı", "pos" if ort_baski <= 0 else "neg")
        with hk2:
            bento_kpi("Arz Şoku / Bolluk", f"+{arz_poz} / -{bol_neg}", "Sözlük", "Kıtlık vs Rekor Hasat", "neu")
        with hk3:
            bento_kpi("Ekonomi Politikası (EPU)", f"{epu_son:+.2f}σ", "FRED", "USEPUINDXM Haber Endeksi", "neg" if epu_son > 0.5 else "pos")
        with hk4:
            bento_kpi("Ticaret & Tarife Vol.", f"{tic_son:+.2f}σ", "FRED", "EMVTRADEPOLEMV Endeksi", "neg" if tic_son > 0.5 else "pos")

        hc1, hc2 = st.columns([1.35, 1])
        with hc1:
            with st.container(border=True):
                ust_b1, ust_b2 = st.columns([2.5, 1])
                with ust_b1:
                    st.markdown(f'<div class="bento-title">{m_bilgi["hammadde"]} — Canlı Haber Başlıkları</div>', unsafe_allow_html=True)
                with ust_b2:
                    if st.button("Haberleri Güncelle", use_container_width=True):
                        canli_rss_yenile()
                        st.cache_data.clear()
                        st.rerun()
                if not ch_sub.empty:
                    goster_kol = [c for c in ["tarih", "baslik", "finbert_duygu", "finbert_guven", "fiyat_baski_skoru", "etki_etiketi"] if c in ch_sub.columns]
                    st.dataframe(ch_sub[goster_kol], use_container_width=True, hide_index=True, height=320)
        with hc2:
            with st.container(border=True):
                st.markdown('<div class="bento-title">FRED Haber Belirsizlik Endeksleri (2012–2025)</div>', unsafe_allow_html=True)
                if not haber_endeks.empty:
                    h_plot = haber_endeks.loc[haber_endeks.index >= "2012-01-01"].copy()
                    fig_h = go.Figure()
                    if "epu_haber_endeksi_z" in h_plot.columns:
                        fig_h.add_trace(go.Scatter(x=h_plot.index, y=h_plot["epu_haber_endeksi_z"], mode="lines", name="EPU Z", line=dict(color="#e5c158", width=2)))
                    if "ticaret_haber_vol_z" in h_plot.columns:
                        fig_h.add_trace(go.Scatter(x=h_plot.index, y=h_plot["ticaret_haber_vol_z"], mode="lines", name="Ticaret Vol Z", line=dict(color="#64748b", width=1.5)))
                    fig_h = dark_plotly_duzeni(fig_h, yukseklik=320, legend_goster=True)
                    st.plotly_chart(fig_h, use_container_width=True)

    # =========================================================================
    # SAYFA 4: FİYAT TAHMİNLERİ
    # =========================================================================
    elif sayfa == "Fiyat Tahminleri":
        with st.container(border=True):
            secili_ufuk = st.radio("Tahmin Ufku (Ay)", options=[1, 3, 6], index=1, horizontal=True)
            t_df = tahmin[(tahmin["hammadde_id"] == secili_hid) & (tahmin["model"] == secili_model) & (tahmin["ufuk"] == secili_ufuk)].copy()
            if not t_df.empty:
                fig_f = go.Figure()
                fig_f.add_trace(go.Scatter(
                    x=t_df["hedef_tarih"], y=t_df["tahmin_fiyat"], mode="lines", name="AI Tahmin",
                    line=dict(color="#e5c158", width=2.2), fill="tozeroy", fillcolor="rgba(229, 193, 88, 0.12)"
                ))
                fig_f.add_trace(go.Scatter(
                    x=t_df["hedef_tarih"], y=t_df["gercek_fiyat"], mode="lines", name="Gerçek Fiyat",
                    line=dict(color="#94a3b8", width=1.8)
                ))
                fig_f = dark_plotly_duzeni(fig_f, yukseklik=420, legend_goster=True)
                st.plotly_chart(fig_f, use_container_width=True)

    # =========================================================================
    # SAYFA 5: ENVANTER & BACKTEST
    # =========================================================================
    elif sayfa == "Envanter & Backtest":
        with st.container(border=True):
            st.markdown(f'<div class="bento-title">2020–2024 Out-of-Sample Simülasyon Sonuçları ({s_carpan}x, shift=1)</div>', unsafe_allow_html=True)
            st.dataframe(sim_alt, use_container_width=True, hide_index=True)

        with st.container(border=True):
            st.markdown('<div class="bento-title">Depo Stok Seviyesi ve Sipariş Zamanlaması</div>', unsafe_allow_html=True)
            st_rop = sim_stok[(sim_stok["hammadde_id"] == secili_hid) & (sim_stok["politika"] == "rop_eoq")]
            st_ai = sim_stok[(sim_stok["hammadde_id"] == secili_hid) & (sim_stok["politika"] == secili_model)]
            fig_st = go.Figure()
            if not st_ai.empty:
                fig_st.add_trace(go.Scatter(x=st_ai["tarih"], y=st_ai["stok_ton"], mode="lines", name=secili_model, line=dict(color="#e5c158", width=2.2), fill="tozeroy", fillcolor="rgba(229, 193, 88, 0.10)"))
            if not st_rop.empty:
                fig_st.add_trace(go.Scatter(x=st_rop["tarih"], y=st_rop["stok_ton"], mode="lines", name="Klasik ROP-EOQ", line=dict(color="#64748b", width=1.5, dash="dot")))
            fig_st = dark_plotly_duzeni(fig_st, yukseklik=340, legend_goster=True)
            st.plotly_chart(fig_st, use_container_width=True)

    # =========================================================================
    # SAYFA 6: İSTATİSTİKSEL DENETİM
    # =========================================================================
    elif sayfa == "İstatistiksel Denetim":
        with st.container(border=True):
            st.markdown('<div class="bento-title">Walk-Forward, Working Etkisi (ar1_e_oran) ve Diebold-Mariano Tablosu</div>', unsafe_allow_html=True)
            st.dataframe(tah_ozet, use_container_width=True, hide_index=True, height=440)

    # =========================================================================
    # SAYFA 7: ABC ANALİZİ & RAPOR
    # =========================================================================
    elif sayfa == "ABC Analizi & Rapor":
        with st.container(border=True):
            st.markdown('<div class="bento-title">Otomatik Yönetici Raporu Dışa Aktarma</div>', unsafe_allow_html=True)
            st.markdown('<div class="bento-sub">Seçili hammadde, model, güncel stok ve FinBERT haberleriyle anlık rapor üretir.</div>', unsafe_allow_html=True)

            tarih_etiket = datetime.now().strftime("%Y%m%d_%H%M")
            excel_bytes = excel_rapor_uret(
                m_bilgi, secili_model, s_carpan, mevcut_stok, ai_eoq, ai_rop,
                hedef_fiyat_3ay, beklenen_3ay_pct, rejim_etiketi,
                sim_tasarruf_usd, sim_tasarruf_pct, sim_hizmet,
                env_tablo, sim_alt, canli_haber, secili_hid
            )
            html_bytes = yonetici_ozeti_html_uret(
                m_bilgi, secili_model, s_carpan, mevcut_stok, ai_eoq, ai_rop,
                klasik_eoq, klasik_rop, hedef_fiyat_3ay, beklenen_3ay_pct,
                rejim_etiketi, sim_tasarruf_usd, sim_tasarruf_pct, sim_hizmet,
                sim_alt, canli_haber, secili_hid
            )

            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.download_button(
                    label="Çok Sekmeli Excel Raporu İndir (.xlsx)",
                    data=excel_bytes,
                    file_name=f"TOMODITY_Rapor_{secili_hid}_{tarih_etiket}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            with r_col2:
                st.download_button(
                    label="Yönetici Özeti İndir (.html / Yazdırılabilir PDF)",
                    data=html_bytes,
                    file_name=f"TOMODITY_Yonetici_Ozeti_{secili_hid}_{tarih_etiket}.html",
                    mime="text/html",
                    use_container_width=True,
                )

        c1, c2 = st.columns([1.4, 1])
        with c1:
            with st.container(border=True):
                st.markdown('<div class="bento-title">Fabrika Envanter Parametreleri (EOQ, ROP, SS)</div>', unsafe_allow_html=True)
                st.dataframe(env_tablo.reset_index(drop=True), use_container_width=True, hide_index=True)
        with c2:
            with st.container(border=True):
                st.markdown('<div class="bento-title">ABC Harcama Dağılımı</div>', unsafe_allow_html=True)
                fig_pie = px.pie(
                    env_tablo.reset_index(), values="yillik_harcama_usd", names="hammadde",
                    hole=0.6, color="ABC",
                    color_discrete_map={"A": "#e5c158", "B": "#3b82f6", "C": "#64748b"},
                )
                fig_pie = dark_plotly_duzeni(fig_pie, yukseklik=300, legend_goster=True)
                st.plotly_chart(fig_pie, use_container_width=True)


if __name__ == "__main__":
    main()
