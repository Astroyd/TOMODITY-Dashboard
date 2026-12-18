r"""
TOMODITY — Predictive Commodity Intelligence // Satın Alma ve Envanter Karar Destek Sistemi
-------------------------------------------------------------------------------------------
Tasarım dili : Deep Navy & Brushed Gold
Renk paleti  : #091224 (zemin, %60) · #0f1c34 (kart, %30) · #e5c158 (altın vurgu, %10)
               Zümrüt / mercan yalnızca anlam taşıdığı yerde (iyi / kötü) kullanılır.
Tipografi    : Inter (arayüz) + Newsreader (sayfa başlığı ve büyük rakamlar), 3 ağırlık: 400 / 500 / 600

Çalıştırmak için:
    & c:\python315\python.exe -m streamlit run 08_dashboard.py

Koyu temanın tablolara ve girdilere de uygulanması için config.toml dosyasını
proje klasöründeki  .streamlit/config.toml  yoluna koyun.
"""

import io
import re
import sqlite3
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. SAYFA YAPILANDIRMASI VE TASARIM SİSTEMİ (CSS)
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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');

    :root {
        /* Yüzeyler: zemin (L0) → kart (L1) → yükseltilmiş (L2) */
        --bg-canvas: #091224;
        --bg-sidebar: #070e1c;
        --bg-card: #0f1c34;
        --bg-raised: #142544;
        --bg-track: #1b2e50;

        /* Kenarlıklar */
        --line: rgba(229, 193, 88, 0.14);
        --line-strong: rgba(229, 193, 88, 0.34);
        --line-neutral: rgba(148, 163, 184, 0.16);

        /* Metin (kart üzerinde en az 4.5:1 kontrast) */
        --text: #f8fafc;
        --text-2: #b4c0d4;
        --text-3: #8494ad;

        /* Vurgu ve anlam renkleri */
        --gold: #e5c158;
        --gold-soft: rgba(229, 193, 88, 0.10);
        --pos: #34d399;
        --neg: #f87171;
        --slate: #7c93b8;

        --font-ui: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        --font-display: 'Newsreader', Georgia, 'Times New Roman', serif;

        --r-card: 12px;
        --r-ctl: 8px;
        --r-bar: 4px;
    }

    /* ---------- Zemin ve genel yapı ---------- */
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        background-color: var(--bg-canvas) !important;
        color: var(--text) !important;
        font-family: var(--font-ui) !important;
    }
    .block-container {
        max-width: 1440px;
        padding: 32px 40px 64px 40px !important;
    }
    header[data-testid="stHeader"] { background: transparent !important; }
    #MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {
        display: none !important;
    }
    div[data-testid="stHorizontalBlock"] { gap: 16px !important; }
    div[data-testid="stVerticalBlock"] { gap: 16px; }

    :focus-visible {
        outline: 2px solid var(--gold) !important;
        outline-offset: 2px !important;
    }

    /* ---------- Kartlar (HTML kartları ve Streamlit container'ları aynı yüzey) ---------- */
    .t-card,
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--line) !important;
        border-radius: var(--r-card) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
    }
    .t-card { padding: 24px; }
    div[data-testid="stVerticalBlockBorderWrapper"] { padding: 24px !important; }

    .card-head { margin-bottom: 16px; }
    .card-title {
        font-size: 1rem;
        font-weight: 600;
        line-height: 1.25;
        color: var(--text);
        margin: 0;
    }
    .card-sub {
        font-size: 0.875rem;
        line-height: 1.5;
        color: var(--text-3);
        margin: 4px 0 0 0;
    }

    /* ---------- Sayfa başlığı ---------- */
    .page-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        flex-wrap: wrap;
        gap: 24px;
        padding-bottom: 24px;
        margin-bottom: 8px;
        border-bottom: 1px solid var(--line-neutral);
    }
    div[data-testid="stMarkdownContainer"] .page-title {
        font-family: var(--font-display);
        font-size: 2rem;
        font-weight: 600;
        line-height: 1.2;
        letter-spacing: -0.01em;
        color: var(--text);
        margin: 0;
        padding: 0;
    }
    .page-desc {
        font-size: 0.875rem;
        line-height: 1.5;
        color: var(--text-2);
        margin: 8px 0 0 0;
        max-width: 65ch;
    }
    .page-meta { display: flex; gap: 24px; margin: 0; flex-wrap: wrap; }
    .page-meta > div { padding-left: 24px; border-left: 1px solid var(--line-neutral); }
    .page-meta > div:first-child { padding-left: 0; border-left: 0; }
    .page-meta dt { font-size: 0.75rem; line-height: 1.4; color: var(--text-3); margin: 0; font-weight: 400; }
    .page-meta dd { font-size: 0.875rem; line-height: 1.5; color: var(--text); margin: 2px 0 0 0; font-weight: 500; font-variant-numeric: tabular-nums; }

    /* ---------- Sol menü ---------- */
    section[data-testid="stSidebar"] {
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--line) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        font-size: 0.875rem !important;
        color: var(--text-2) !important;
        font-weight: 400 !important;
    }
    .brand-header {
        display: flex; align-items: center; gap: 12px;
        padding: 8px 4px 16px 4px;
        border-bottom: 1px solid var(--line);
        margin-bottom: 16px;
    }
    .brand-logo {
        width: 32px; height: 32px; border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        font-weight: 600; font-size: 1rem;
    }
    .brand-name { font-size: 1rem; font-weight: 600; letter-spacing: 0.04em; }
    .sb-divider-line { border-bottom: 1px solid var(--line); margin: 8px 0 16px 0; }
    .sb-section {
        font-size: 0.75rem;
        line-height: 1.4;
        font-weight: 500;
        color: var(--text-3);
        margin: 24px 0 8px 4px;
    }
    .sb-foot {
        font-size: 0.75rem; line-height: 1.4; color: var(--text-3);
        margin-top: 32px; padding-top: 16px; border-top: 1px solid var(--line-neutral);
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px !important; }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        width: 100%;
        background-color: transparent !important;
        border: 1px solid transparent !important;
        border-radius: var(--r-ctl) !important;
        padding: 8px 12px !important;
        cursor: pointer;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: rgba(229, 193, 88, 0.06) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
        font-size: 0.875rem !important;
        font-weight: 500 !important;
        line-height: 1.5 !important;
        color: var(--text-2) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] {
        background-color: var(--bg-raised) !important;
        border-color: var(--line-strong) !important;
        box-shadow: inset 3px 0 0 var(--gold) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] p {
        color: var(--text) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background-color: var(--bg-raised) !important;
        border-color: var(--line-strong) !important;
        box-shadow: inset 3px 0 0 var(--gold) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
        color: var(--text) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:focus-visible) {
        outline: 2px solid var(--gold);
        outline-offset: 2px;
    }

    /* ---------- Girdiler ve butonlar ---------- */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"],
    div[data-baseweb="base-input"] {
        background-color: var(--bg-card) !important;
        border-color: var(--line-neutral) !important;
        border-radius: var(--r-ctl) !important;
    }
    div[data-testid="stWidgetLabel"] p { font-size: 0.875rem; color: var(--text-2); }

    .stButton > button,
    .stDownloadButton > button {
        min-height: 40px;
        border-radius: var(--r-ctl);
        font-size: 0.875rem;
        font-weight: 500;
        background: transparent;
        color: var(--text);
        border: 1px solid var(--line-strong);
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: var(--gold);
        color: var(--text);
    }
    button[data-testid="stBaseButton-primary"],
    button[kind="primary"] {
        background-color: var(--gold) !important;
        border-color: var(--gold) !important;
    }
    button[data-testid="stBaseButton-primary"] p,
    button[kind="primary"] p { color: #091224 !important; font-weight: 600 !important; }
    button[data-testid="stBaseButton-primary"]:hover,
    button[kind="primary"]:hover { filter: brightness(1.06); }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line-neutral);
        border-radius: var(--r-ctl);
        overflow: hidden;
    }

    /* ---------- KPI kartı ---------- */
    .kpi {
        min-height: 136px;
        display: flex;
        flex-direction: column;
        gap: 8px;
    }
    .kpi-label { font-size: 0.875rem; line-height: 1.5; color: var(--text-2); }
    .kpi-val {
        font-family: var(--font-display);
        font-size: 1.75rem;
        font-weight: 600;
        line-height: 1.2;
        color: var(--text);
        font-variant-numeric: lining-nums tabular-nums;
    }
    .kpi-foot {
        display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 12px;
        font-size: 0.75rem; line-height: 1.4; color: var(--text-3);
        margin-top: auto;
    }
    .delta { font-size: 0.875rem; font-weight: 500; font-variant-numeric: tabular-nums; }
    .delta.pos { color: var(--pos); }
    .delta.neg { color: var(--neg); }
    .delta.neu { color: var(--gold); }

    /* ---------- Karar kartı (ana sayfanın tek vurgusu) ---------- */
    .hero {
        display: grid;
        grid-template-columns: minmax(0, 1.65fr) minmax(0, 1fr);
        padding: 0;
        overflow: hidden;
    }
    .hero-main { padding: 32px; }
    .hero-side { padding: 32px; border-left: 1px solid var(--line); }
    .hero-verdict {
        font-family: var(--font-display);
        font-size: 2.5rem;
        font-weight: 600;
        line-height: 1.1;
        letter-spacing: -0.02em;
        margin: 8px 0 0 0;
    }
    .hero-verdict.act { color: var(--gold); }
    .hero-verdict.wait { color: var(--pos); }
    .hero-line { font-size: 1rem; line-height: 1.55; color: var(--text-2); margin: 12px 0 0 0; max-width: 65ch; }
    .hero-line b { color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }

    .stk { position: relative; margin: 56px 0 48px 0; }
    .stk-track { position: relative; height: 12px; border-radius: 6px; background: var(--bg-track); }
    .stk-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px; }
    .stk-fill.act { background: var(--gold); }
    .stk-fill.wait { background: var(--pos); }
    .stk-tick { position: absolute; top: -8px; bottom: -8px; width: 2px; transform: translateX(-1px); }
    .stk-tick.ai { background: var(--text); }
    .stk-tick.cl { background: var(--text-3); }
    .stk-tick span {
        position: absolute; left: 50%; transform: translateX(-50%);
        white-space: nowrap; font-size: 0.75rem; line-height: 1.4; color: var(--text-2);
        font-variant-numeric: tabular-nums;
    }
    .stk-tick.ai span { bottom: calc(100% + 4px); color: var(--text); font-weight: 500; }
    .stk-tick.cl span { top: calc(100% + 4px); }
    .stk-tick.edge-l span { left: 0; transform: none; }
    .stk-tick.edge-r span { left: auto; right: 0; transform: none; }

    .stat-row { display: flex; flex-wrap: wrap; gap: 8px 40px; }
    .stat small { display: block; font-size: 0.75rem; line-height: 1.4; color: var(--text-3); }
    .stat b { font-size: 1rem; font-weight: 500; line-height: 1.5; color: var(--text); font-variant-numeric: tabular-nums; }

    .hero-price {
        font-family: var(--font-display);
        font-size: 2.5rem;
        font-weight: 600;
        line-height: 1.1;
        letter-spacing: -0.02em;
        color: var(--text);
        margin: 8px 0 4px 0;
        font-variant-numeric: lining-nums tabular-nums;
    }
    .hero-price small { font-family: var(--font-ui); font-size: 0.875rem; font-weight: 400; letter-spacing: 0; color: var(--text-3); margin-left: 4px; }

    /* ---------- Anahtar-değer listeleri ---------- */
    .kv {
        display: flex; justify-content: space-between; align-items: baseline; gap: 16px;
        padding: 12px 0; border-bottom: 1px solid var(--line-neutral);
    }
    .kv:last-child { border-bottom: 0; padding-bottom: 0; }
    .kv > span { font-size: 0.875rem; line-height: 1.5; color: var(--text-2); }
    .kv > b { font-size: 1rem; font-weight: 500; line-height: 1.5; color: var(--text); font-variant-numeric: tabular-nums; text-align: right; }
    .kv > b small { display: block; font-size: 0.75rem; font-weight: 400; color: var(--text-3); }
    .kv > b.gold { color: var(--gold); }

    .meter { height: 8px; border-radius: var(--r-bar); background: var(--bg-track); overflow: hidden; margin: 8px 0 4px 0; }
    .meter > i { display: block; height: 100%; background: var(--gold); border-radius: var(--r-bar); }
    .meter-cap { display: flex; justify-content: space-between; font-size: 0.75rem; color: var(--text-3); }

    /* ---------- Faktör çubukları (iki yönlü) ---------- */
    .fx-row {
        display: grid;
        grid-template-columns: minmax(0, 1.2fr) minmax(0, 1.6fr) 56px;
        align-items: center; gap: 16px;
        padding: 12px 0; border-bottom: 1px solid var(--line-neutral);
    }
    .fx-name { font-size: 0.875rem; line-height: 1.5; color: var(--text-2); }
    .fx-axis { position: relative; height: 8px; border-radius: var(--r-bar); background: var(--bg-track); }
    .fx-axis::after { content: ""; position: absolute; left: 50%; top: -4px; bottom: -4px; width: 1px; background: var(--text-3); }
    .fx-bar { position: absolute; top: 0; bottom: 0; border-radius: var(--r-bar); }
    .fx-bar.p { left: 50%; background: var(--gold); }
    .fx-bar.n { right: 50%; background: var(--slate); }
    .fx-val { font-size: 0.875rem; font-weight: 500; text-align: right; color: var(--text); font-variant-numeric: tabular-nums; }
    .fx-note { font-size: 0.75rem; line-height: 1.4; color: var(--text-3); margin: 12px 0 0 0; }

    /* ---------- Tablo ---------- */
    .clean-table { width: 100%; border-collapse: collapse; }
    .clean-table th {
        text-align: left; font-size: 0.75rem; font-weight: 500; line-height: 1.4;
        color: var(--text-3); padding: 8px; border-bottom: 1px solid var(--line);
    }
    .clean-table td {
        font-size: 0.875rem; line-height: 1.5; color: var(--text);
        padding: 12px 8px; border-bottom: 1px solid var(--line-neutral);
    }
    .clean-table tr:last-child td { border-bottom: 0; }
    .clean-table td.num, .clean-table th.num { text-align: right; font-variant-numeric: tabular-nums; }
    .clean-table tr.sel td { background: var(--gold-soft); }
    .clean-table tr.sel td:first-child { box-shadow: inset 3px 0 0 var(--gold); font-weight: 500; }
    .clean-table td.pos { color: var(--pos); font-weight: 500; }
    .clean-table td.neg { color: var(--neg); font-weight: 500; }

    /* ---------- Haber akışı ---------- */
    .feed { max-height: 480px; overflow-y: auto; margin-right: -8px; padding-right: 8px; }
    .feed-item {
        display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 16px;
        padding: 16px 0; border-bottom: 1px solid var(--line-neutral);
    }
    .feed-item:first-child { padding-top: 0; }
    .feed-item:last-child { border-bottom: 0; }
    .feed-title { font-size: 1rem; font-weight: 500; line-height: 1.4; color: var(--text); text-decoration: none; }
    a.feed-title:hover { color: var(--gold); text-decoration: underline; }
    .feed-meta { display: flex; flex-wrap: wrap; gap: 4px 16px; margin-top: 4px; font-size: 0.75rem; line-height: 1.4; color: var(--text-3); }
    .feed-score { text-align: right; white-space: nowrap; }
    .feed-score b { display: block; font-size: 1rem; font-weight: 600; font-variant-numeric: tabular-nums; }
    .feed-score small { font-size: 0.75rem; color: var(--text-3); }
    .feed-score.pos b { color: var(--pos); }
    .feed-score.neg b { color: var(--neg); }
    .feed-score.neu b { color: var(--text-2); }

    /* ---------- Sade açıklama ve özet cümlesi ---------- */
    .takeaway { font-size: 1rem; line-height: 1.55; color: var(--text-2); margin: 0 0 16px 0; max-width: 65ch; }
    .takeaway b { color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }
    .plain-list { margin: 0; padding-left: 20px; font-size: 0.875rem; line-height: 1.6; color: var(--text-2); }
    .plain-list li { margin-bottom: 12px; }
    .plain-list li:last-child { margin-bottom: 0; }
    .plain-list b { color: var(--text); font-weight: 500; }
    div[data-testid="stExpander"] { border: 1px solid var(--line-neutral) !important; border-radius: var(--r-ctl) !important; background: transparent !important; }

    /* ---------- Boş durum ---------- */
    .empty { padding: 32px 0; max-width: 56ch; }
    .empty-title { font-size: 1rem; font-weight: 600; line-height: 1.4; color: var(--text); }
    .empty p { font-size: 0.875rem; line-height: 1.5; color: var(--text-2); margin: 4px 0 0 0; }

    /* ---------- Dar ekran ---------- */
    @media (max-width: 900px) {
        .block-container { padding: 24px 16px 48px 16px !important; }
        .hero { grid-template-columns: minmax(0, 1fr); }
        .hero-side { border-left: 0; border-top: 1px solid var(--line); }
        .hero-main, .hero-side { padding: 24px; }
        .hero-verdict, .hero-price { font-size: 2rem; }
        .page-meta > div { padding-left: 0; border-left: 0; }
        .fx-row { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) 48px; }
    }

    /* ---------- Hareket azaltma tercihi ---------- */
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation: none !important;
            transition: none !important;
            scroll-behavior: auto !important;
        }
    }
</style>
""", unsafe_allow_html=True)


DB = Path("data/envanter.db")
DIS_CSV = Path("data/dis_degiskenler.csv")
TAHMIN_CSV = Path("data/hibrit_tahmin_sonuc.csv")
SIM_CSV = Path("data/hibrit_simulasyon_sonuc.csv")
HABER_ENDEKS_CSV = Path("data/haber_endeksleri.csv")
CANLI_HABER_CSV = Path("data/canli_haberler.csv")
CANLI_VADELI_OZET_CSV = Path("data/canli_vadeli_ozet.csv")
CANLI_VADELI_SERI_CSV = Path("data/canli_vadeli_seri.csv")
CANLI_VADELI_EGRI_CSV = Path("data/canli_vadeli_egri.csv")
CANLI_CHRONOS_CSV = Path("data/canli_chronos_tahmin.csv")
YON_KANIT_CSV = Path("data/yon_dogrulugu_kanit.csv")

ADLAR = {"kaucuk": "Doğal Kauçuk", "aluminyum": "Alüminyum", "bakir": "Bakır"}

# Emtia bazlı önerilen uzman model eşleştirmesi (9/9 senaryoda pozitif kâr: +$251,154)
VARSAYILAN_MODEL = {
    "kaucuk": "haber_hibrit",
    "aluminyum": "pls_makro",
    "bakir": "pls_makro",
}

MODEL_KATALOGU = {
    "haber_hibrit": {
        "ad": "Çok Modlu Haber + Sayısal Hibrit",
        "kisa_ad": "haber_hibrit (Genel Şampiyon · +$213K)",
        "mimari": "Ters-MSE FRED Haber + Sayısal",
        "amac": "3 emtia ve 9 senaryoda 0 zarar ile en yüksek toplam kâr (+$212,962) ve en düşük hata oranı (0.982).",
    },
    "super_hibrit": {
        "ad": "Süper Hibrit (Ters-MSE Üst Topluluk)",
        "kisa_ad": "super_hibrit (9/9 Sıfır Zarar · +$175K)",
        "mimari": "Ters-MSE (PLS + Sayısal + Haber)",
        "amac": "9 senaryonun 8'inde pozitif, 0 zarar (+$174,565) ve yüksek yön doğruluğu (%53.9).",
    },
    "pls_makro": {
        "ad": "PLS Makro & Mikroyapı Faktör Modeli",
        "kisa_ad": "pls_makro (Bakır & Alüminyum · +$152K)",
        "mimari": "Partial Least Squares (2 Gizli Faktör)",
        "amac": "Bakırda en yüksek kâr (+$68,328) ve toplam 9 senaryoda 0 zarar (+$152,143).",
    },
    "auto_pilot": {
        "ad": "Auto-Pilot Karar Faydası Router (Decision Sharpe)",
        "kisa_ad": "auto_pilot (Decision Sharpe · +$113K)",
        "mimari": "Sızıntısız EWMA Decision Sharpe (6 Uzman)",
        "amac": "9/9 sıfır zarar (+$112,632), %99.97 hizmet düzeyi ve 1A'da 3/3 istatistiksel anlamlılık.",
    },
    "quant_yon_hibrit": {
        "ad": "MIDAS Makro & İkame Hibrit",
        "kisa_ad": "quant_yon_hibrit (Kauçuk & Genel · +$73K)",
        "mimari": "Huber + TSS-RidgeCV + COT",
        "amac": "Doğal Kauçukta 1A en düşük hata (0.949) ve toplam +$72,834 net tasarruf.",
    },
    "kantil_asimetrik": {
        "ad": "Kantil Asimetrik & Yön Olasılığı",
        "kisa_ad": "kantil_asimetrik (Şok Koruma · +$68K)",
        "mimari": "Quantile Regression (%50/%75) + Lojistik",
        "amac": "Bakır ve Alüminyum 1A tahmin lideri; toplam +$68,320 net tasarruf (0 zarar).",
    },
    "hibrit_ensemble": {
        "ad": "Kantitatif Formül + ML Topluluğu",
        "kisa_ad": "hibrit_ensemble (9/9 Sıfır Zarar · +$48K)",
        "mimari": "Ters-MSE Uzman Formüller + RidgeCV",
        "amac": "9 senaryonun tamamında sıfır zarar garantisi (+$48,069).",
    },
    "ridge_dis": {
        "ad": "Dış Değişkenli Ridge Regresyon",
        "kisa_ad": "ridge_dis (Makro & İkame · +$44K)",
        "mimari": "L2 Regresyon + TimeSeriesSplit",
        "amac": "Üretim girdileri ve ikame maliyetleriyle optimizasyon (+$43,672).",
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
    "kaucuk": {"petrol_brent": 0.55, "dogalgaz_ab": 0.20, "bakir": 0.15, "aluminyum": 0.10},
    "aluminyum": {"dogalgaz_ab": 0.30, "komur": 0.30, "petrol_brent": 0.20, "bakir": 0.20},
    "bakir": {"petrol_brent": 0.35, "dogalgaz_ab": 0.25, "komur": 0.20, "aluminyum": 0.20},
}

ARZ_SOKU_POZITIF_KELIMELER = [
    "drought", "shortage", "deficit", "ban", "sanctions", "war", "strike", "curb",
    "cut", "tariff", "disruption", "rally", "surge", "jump", "soar", "high", "tight",
    "frost", "flood", "monsoon", "tapping", "leaf disease", "rain", "decline in output", "smelter closure", "low inventory"
]
BOLLUK_NEGATIF_KELIMELER = [
    "surplus", "bumper", "record harvest", "glut", "slump", "recession", "drop",
    "fall", "plunge", "weak demand", "slowdown", "ample", "oversupply", "low price"
]
RSS_SORGULARI = {
    "kaucuk": "natural+rubber+price+SICOM+tire+commodities",
    "aluminyum": "aluminum+price+LME+smelter+commodities",
    "bakir": "copper+price+LME+mining+commodities",
}


# ---------------------------------------------------------------------------
# 2. ARAYÜZ YARDIMCILARI
# ---------------------------------------------------------------------------

SAYFALAR = [
    "Genel Metrikler",
    "Canlı Piyasa & Vadeli Eğri",
    "Bütçe Simülatörü",
    "Haber & Duygu Analizi",
    "Fiyat Tahminleri",
    "Envanter & Backtest",
    "İstatistiksel Denetim",
    "ABC Analizi & Rapor",
]

SAYFA_ACIKLAMA = {
    "Genel Metrikler": "Seçili hammadde için sipariş kararı, fiyat görünümü ve model performansı.",
    "Canlı Piyasa & Vadeli Eğri": "Güncel borsa fiyatları, vadeli eğri yönü ve tüm portföyün anlık görünümü.",
    "Bütçe Simülatörü": "Kendi bütçenizle AI politikasının klasik EOQ'ya göre ne kazandıracağını hesaplayın.",
    "Haber & Duygu Analizi": "Güncel haber başlıklarının fiyat üzerindeki baskısı ve belirsizlik endeksleri.",
    "Fiyat Tahminleri": "Seçili modelin tahminleri ile gerçekleşen fiyatın karşılaştırması.",
    "Envanter & Backtest": "2020–2026 simülasyon sonuçları ve depo stok seviyesi.",
    "İstatistiksel Denetim": "Walk-forward, Working etkisi ve Diebold-Mariano sonuçları.",
    "ABC Analizi & Rapor": "Harcama sınıfları, envanter parametreleri ve rapor dışa aktarma.",
}

HIZMET_HEDEF = {1.28: 90, 1.65: 95, 2.33: 99}

DUYGU_ETIKET = {"positive": "Olumlu", "negative": "Olumsuz", "neutral": "Nötr", "sozluk": "Sözlük"}

_ST_SURUM = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2]) if re.findall(r"\d+", st.__version__) else (0, 0)


def genis() -> dict:
    """Streamlit 1.50+ için width='stretch', daha eski sürümler için use_container_width."""
    return {"width": "stretch"} if _ST_SURUM >= (1, 50) else {"use_container_width": True}


def _h(html: str) -> str:
    """Satır sonlarını temizler: boş satır Markdown'da HTML bloğunu bozmasın."""
    return "".join(s.strip() for s in html.strip().splitlines())


def html_yaz(html: str):
    st.markdown(_h(html), unsafe_allow_html=True)


def kart_basligi(baslik: str, alt: str = ""):
    alt_html = f'<p class="card-sub">{escape(alt)}</p>' if alt else ""
    html_yaz(f'<div class="card-head"><h3 class="card-title">{escape(baslik)}</h3>{alt_html}</div>')


def kpi_karti(baslik: str, deger: str, rozet: str, alt_metin: str, tip: str = "neu"):
    glif = {"+": "▲ ", "-": "▼ ", "−": "▼ "}.get(rozet[:1], "")
    sinif = tip if tip in ("pos", "neg", "neu") else "neu"
    html_yaz(f"""
        <div class="t-card kpi">
            <div class="kpi-label">{escape(baslik)}</div>
            <div class="kpi-val">{escape(deger)}</div>
            <div class="kpi-foot">
                <span class="delta {sinif}">{glif}{escape(rozet)}</span>
                <span>{escape(alt_metin)}</span>
            </div>
        </div>
    """)


def bos_durum(baslik: str, aciklama: str):
    html_yaz(f'<div class="empty"><div class="empty-title">{escape(baslik)}</div><p>{escape(aciklama)}</p></div>')


def sayfa_basligi(sayfa: str, m_bilgi, rejim_etiketi: str, s_carpan):
    html_yaz(f"""
        <header class="page-head">
            <div>
                <h1 class="page-title">{escape(sayfa)}</h1>
                <p class="page-desc">{escape(SAYFA_ACIKLAMA.get(sayfa, ""))}</p>
            </div>
            <dl class="page-meta">
                <div><dt>Hammadde</dt><dd>{escape(str(m_bilgi['hammadde']))} (Sınıf {escape(str(m_bilgi['ABC']))})</dd></div>
                <div><dt>Piyasa rejimi</dt><dd>{escape(rejim_etiketi)}</dd></div>
                <div><dt>Lojistik çarpanı</dt><dd>{s_carpan}x (${m_bilgi['siparis_maliyeti_usd']:,.0f})</dd></div>
            </dl>
        </header>
    """)


def segment(etiket: str, secenekler: list, varsayilan, anahtar: str, bicim=str):
    """Segmentli seçici; eski Streamlit sürümlerinde yatay radyoya düşer."""
    if hasattr(st, "segmented_control"):
        v = st.segmented_control(etiket, secenekler, default=varsayilan, key=anahtar, format_func=bicim)
        return v if v is not None else varsayilan
    return st.radio(etiket, secenekler, index=secenekler.index(varsayilan), key=anahtar, format_func=bicim, horizontal=True)


def plotly_goster(fig: go.Figure):
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, **genis())


def tablo_goster(df: pd.DataFrame, ayar: dict | None = None, yukseklik: int | None = None):
    kolon_ayar = {k: v for k, v in (ayar or {}).items() if k in df.columns}
    kwargs = dict(hide_index=True, column_config=kolon_ayar or None, **genis())
    if yukseklik:
        kwargs["height"] = yukseklik
    st.dataframe(df, **kwargs)


def dark_plotly_duzeni(fig: go.Figure, yukseklik: int = 260, legend_goster: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=yukseklik,
        showlegend=legend_goster,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#b4c0d4"),
        margin=dict(l=8, r=8, t=8, b=8),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#142544", bordercolor="rgba(229,193,88,0.34)", font=dict(color="#f8fafc", family="Inter, sans-serif", size=12)),
        xaxis=dict(
            showgrid=False, zeroline=False,
            linecolor="rgba(148,163,184,0.20)",
            tickfont=dict(family="Inter, sans-serif", size=12, color="#8494ad"),
            title="",
        ),
        yaxis=dict(
            showgrid=True, gridcolor="rgba(148,163,184,0.12)", zeroline=False,
            linecolor="rgba(148,163,184,0.20)",
            tickfont=dict(family="Inter, sans-serif", size=12, color="#8494ad"),
            title="", automargin=True,
        ),
    )
    if legend_goster:
        fig.update_layout(
            legend=dict(
                orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0,
                font=dict(size=12, color="#b4c0d4"), bgcolor="rgba(0,0,0,0)",
            )
        )
    return fig


def karar_karti(m_bilgi, model_adi_str, mevcut_stok, ai_rop, klasik_rop, ai_eoq, guvenlik_stogu,
                onerilen_ton, siparis_gerek, hedef_fiyat, beklenen_pct, spot, ort12):
    olcek = max(mevcut_stok, ai_rop, klasik_rop, 1.0) * 1.2

    def yuzde(v: float) -> float:
        return max(0.0, min(100.0, v / olcek * 100.0))

    def kenar(p: float) -> str:
        return " edge-l" if p < 12 else (" edge-r" if p > 88 else "")

    p_stok, p_ai, p_kl = yuzde(mevcut_stok), yuzde(ai_rop), yuzde(klasik_rop)
    fark = ai_rop - mevcut_stok
    if siparis_gerek:
        baslik, sinif = "Sipariş ver", "act"
        if fark > 0.05:
            cumle = f"Mevcut stok, AI sipariş eşiğinin <b>{fark:,.1f} ton</b> altında. Önerilen sipariş miktarı <b>{onerilen_ton:,.1f} ton</b>."
        else:
            cumle = f"Mevcut stok sipariş eşiğine ulaştı. Önerilen sipariş miktarı <b>{onerilen_ton:,.1f} ton</b>."
    else:
        baslik, sinif = "Beklemede", "wait"
        cumle = f"Mevcut stok, sipariş eşiğinin <b>{-fark:,.1f} ton</b> üzerinde. Şimdilik sipariş gerekmiyor."

    delta_sinif = "pos" if beklenen_pct >= 0 else "neg"
    glif = "▲" if beklenen_pct >= 0 else "▼"
    aria = (f"Mevcut stok {mevcut_stok:,.1f} ton. AI sipariş eşiği {ai_rop:,.1f} ton, "
            f"klasik sipariş eşiği {klasik_rop:,.1f} ton.")

    html_yaz(f"""
        <div class="t-card hero">
            <div class="hero-main">
                <h3 class="card-title">Sipariş kararı</h3>
                <div class="hero-verdict {sinif}">{baslik}</div>
                <p class="hero-line">{cumle}</p>
                <div class="stk" role="img" aria-label="{escape(aria)}">
                    <div class="stk-track">
                        <div class="stk-fill {sinif}" style="width:{p_stok:.2f}%"></div>
                        <div class="stk-tick ai{kenar(p_ai)}" style="left:{p_ai:.2f}%"><span>AI eşiği {ai_rop:,.0f} T</span></div>
                        <div class="stk-tick cl{kenar(p_kl)}" style="left:{p_kl:.2f}%"><span>Klasik eşik {klasik_rop:,.0f} T</span></div>
                    </div>
                </div>
                <div class="stat-row">
                    <div class="stat"><small>Mevcut stok</small><b>{mevcut_stok:,.1f} T</b></div>
                    <div class="stat"><small>Güvenlik stoğu</small><b>{guvenlik_stogu:,.1f} T</b></div>
                    <div class="stat"><small>Optimize parti (AI EOQ)</small><b>{ai_eoq:,.1f} T</b></div>
                </div>
            </div>
            <div class="hero-side">
                <h3 class="card-title">Üç aylık fiyat görünümü</h3>
                <div class="hero-price">${hedef_fiyat:,.1f}<small>/ton</small></div>
                <span class="delta {delta_sinif}">{glif} {beklenen_pct:+.1f}% beklenen değişim</span>
                <div style="margin-top:24px">
                    <div class="kv"><span>Güncel spot fiyat</span><b>${spot:,.1f}</b></div>
                    <div class="kv"><span>12 aylık ortalama</span><b>${ort12:,.1f}</b></div>
                    <div class="kv"><span>Tahmin modeli</span><b>{escape(model_adi_str)}</b></div>
                </div>
            </div>
        </div>
    """)


def faktor_cubuklari(faktorler: dict, v_now: float):
    satirlar = ""
    for ad, z in faktorler.items():
        genislik = min(abs(z), 3.0) / 3.0 * 50.0
        sinif = "p" if z >= 0 else "n"
        satirlar += (
            f'<div class="fx-row"><span class="fx-name">{escape(ad)}</span>'
            f'<div class="fx-axis" role="img" aria-label="{escape(ad)} {z:+.2f} sigma">'
            f'<div class="fx-bar {sinif}" style="width:{genislik:.1f}%"></div></div>'
            f'<span class="fx-val">{z:+.2f}</span></div>'
        )
    html_yaz(
        satirlar
        + f'<p class="fx-note">Değerler standart sapma (σ) cinsindendir; çubuklar ±3σ ile sınırlıdır. '
          f'12 aylık oynaklık: %{v_now * 100:.1f}</p>'
    )


def politika_tablosu(sim_alt: pd.DataFrame, secili_model: str):
    s_tab = sim_alt[~sim_alt["politika"].isin(["mukemmel", "sabit_aralik"])].sort_values("tasarruf_usd", ascending=False).head(5)
    satirlar = ""
    for _, r in s_tab.iterrows():
        t_val = float(r["tasarruf_usd"])
        renk = "pos" if t_val >= 0 else "neg"
        sel = ' class="sel"' if r["politika"] == secili_model else ""
        satirlar += (
            f"<tr{sel}><td>{escape(model_adi(str(r['politika'])))}</td>"
            f"<td class='num'>{r['yillik_siparis']:.1f}/yıl</td>"
            f"<td class='num {renk}'>${t_val:+,.0f}</td></tr>"
        )
    html_yaz(
        '<table class="clean-table"><thead><tr><th>Model</th><th class="num">Sipariş</th><th class="num">Net kâr</th></tr></thead>'
        f"<tbody>{satirlar}</tbody></table>"
    )


def _tarih_kisa(deger) -> str:
    t = pd.to_datetime(deger, errors="coerce", utc=True)
    return t.strftime("%d.%m.%Y %H:%M") if pd.notna(t) else str(deger)


def haber_akisi(df: pd.DataFrame):
    d = df.copy()
    d["_t"] = pd.to_datetime(d["tarih"], errors="coerce", utc=True) if "tarih" in d.columns else pd.NaT
    d = d.sort_values("_t", ascending=False, na_position="last")
    ogeler = ""
    for _, r in d.iterrows():
        baslik = escape(str(r.get("baslik", "")))
        link = str(r.get("link", "") or "")
        baslik_html = (
            f'<a class="feed-title" href="{escape(link, quote=True)}" target="_blank" rel="noopener noreferrer">{baslik}</a>'
            if link.startswith("http") else f'<span class="feed-title">{baslik}</span>'
        )
        skor = float(r.get("fiyat_baski_skoru", 0.0) or 0.0)
        sinif = "neg" if skor > 0 else ("pos" if skor < 0 else "neu")
        glif = "▲ " if skor > 0 else ("▼ " if skor < 0 else "")
        duygu = DUYGU_ETIKET.get(str(r.get("finbert_duygu", "")).lower(), str(r.get("finbert_duygu", "")))
        guven = float(r.get("finbert_guven", 0.0) or 0.0) * 100.0
        guven_html = f"<span>Güven %{guven:.0f}</span>" if guven > 0 else ""
        ogeler += (
            f'<div class="feed-item"><div>{baslik_html}'
            f'<div class="feed-meta"><span>{escape(_tarih_kisa(r.get("tarih", "")))}</span>'
            f'<span>{escape(duygu)}</span>{guven_html}<span>{escape(str(r.get("etki_etiketi", "")))}</span></div></div>'
            f'<div class="feed-score {sinif}"><b>{glif}{skor:+.3f}</b><small>Baskı skoru</small></div></div>'
        )
    html_yaz(f'<div class="feed" tabindex="0" role="region" aria-label="Haber başlıkları">{ogeler}</div>')


ENV_ETIKET = {
    "hammadde": st.column_config.TextColumn("Hammadde"),
    "ABC": st.column_config.TextColumn("Sınıf"),
    "aylik_talep_ton": st.column_config.NumberColumn("Aylık talep (T)", format="%.1f"),
    "talep_std_ton": st.column_config.NumberColumn("Talep std. (T)", format="%.1f"),
    "guncel_fiyat_usd": st.column_config.NumberColumn("Güncel fiyat ($)", format="$%.1f"),
    "ort_fiyat_usd": st.column_config.NumberColumn("12A ort. fiyat ($)", format="$%.1f"),
    "yillik_harcama_usd": st.column_config.NumberColumn("Yıllık harcama ($)", format="$%.0f"),
    "butce_payi_pct": st.column_config.NumberColumn("Bütçe payı (%)", format="%.1f"),
    "siparis_maliyeti_usd": st.column_config.NumberColumn("Sipariş maliyeti ($)", format="$%.0f"),
    "tutma_orani_pct": st.column_config.NumberColumn("Tutma oranı (%)", format="%.1f"),
    "tedarik_suresi_ay": st.column_config.NumberColumn("Tedarik süresi (ay)", format="%d"),
    "EOQ_ton": st.column_config.NumberColumn("EOQ (T)", format="%.1f"),
    "guvenlik_stogu_ton": st.column_config.NumberColumn("Güvenlik stoğu (T)", format="%.1f"),
    "ROP_ton": st.column_config.NumberColumn("ROP (T)", format="%.1f"),
    "yillik_siparis_sayisi": st.column_config.NumberColumn("Yıllık sipariş sayısı", format="%.1f"),
}


def model_adi(kod: str) -> str:
    ozel = {"rop_eoq": "Klasik ROP-EOQ", "sabit_aralik": "Sabit aralıklı sipariş", "mukemmel": "Mükemmel öngörü (teorik)"}
    return ozel.get(kod, MODEL_KATALOGU.get(kod, {}).get("ad", kod))


def yatay_cubuk(adlar: list, degerler: list, secili_ad: str | None, yukseklik: int = 300,
                para: bool = True, referans: float | None = None, iyi_dusuk: bool = False) -> go.Figure:
    """Büyükten küçüğe sıralı, yatay, sade çubuk grafiği. Seçili çubuk belirgin gösterilir."""
    sirali = sorted(zip(adlar, degerler), key=lambda t: t[1], reverse=not iyi_dusuk)
    sirali = list(reversed(sirali))
    ad_l = [f"★ {a}" if (secili_ad and a == secili_ad) else a for a, _ in sirali]
    deg_l = [float(v) for _, v in sirali]
    if iyi_dusuk:
        renkler = ["#34d399" if v < (referans if referans is not None else 0) else "#f87171" for v in deg_l]
    else:
        renkler = ["#34d399" if v >= 0 else "#f87171" for v in deg_l]
    opak = [1.0 if (secili_ad is None or a == secili_ad) else 0.52 for a, _ in sirali]
    metin = [f"${v:+,.0f}" if para else f"{v:.2f}" for v in deg_l]
    fig = go.Figure(go.Bar(
        x=deg_l, y=ad_l, orientation="h", marker_color=renkler, marker_opacity=opak,
        text=metin, textposition="outside", textfont=dict(size=12, color="#b4c0d4"), cliponaxis=False,
        hovertemplate="%{x:$,.0f}<extra></extra>" if para else "%{x:.2f}<extra></extra>",
    ))
    fig = dark_plotly_duzeni(fig, yukseklik=yukseklik)
    fig.update_layout(hovermode="closest", margin=dict(l=8, r=72, t=8, b=8), bargap=0.35)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)", tickprefix="$" if para else "", zeroline=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12, color="#e2e8f0"))
    zero = referans if referans is not None else 0
    fig.add_vline(x=zero, line_color="rgba(229,193,88,0.65)", line_width=1.2, line_dash="dash")
    return fig


@st.cache_data
def verileri_yukle(dosya_surumu: tuple):
    if not DB.exists():
        st.error("Veritabanı bulunamadı: data/envanter.db yok. 03, 18 ve 17 numaralı scriptleri sırayla çalıştırıp veritabanını oluşturun, ardından sayfayı yenileyin.")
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
    vadeli_ozet = pd.read_csv(CANLI_VADELI_OZET_CSV) if CANLI_VADELI_OZET_CSV.exists() else pd.DataFrame()
    vadeli_seri = pd.read_csv(CANLI_VADELI_SERI_CSV, parse_dates=["tarih"]) if CANLI_VADELI_SERI_CSV.exists() else pd.DataFrame()
    vadeli_egri = pd.read_csv(CANLI_VADELI_EGRI_CSV) if CANLI_VADELI_EGRI_CSV.exists() else pd.DataFrame()
    chronos_df = pd.read_csv(CANLI_CHRONOS_CSV, parse_dates=["hedef_tarih"]) if CANLI_CHRONOS_CSV.exists() else pd.DataFrame()
    yon_kanit = pd.read_csv(YON_KANIT_CSV) if YON_KANIT_CSV.exists() else pd.DataFrame()
    return ham, fiyat, tuketim, tahmin, sim_stok, sim_siparis, dis_df, tah_ozet, sim_ozet, haber_endeks, canli_haber, vadeli_ozet, vadeli_seri, vadeli_egri, chronos_df, yon_kanit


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
        elif hid == "kaucuk" and "petrol_brent" in dis_df.columns:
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
    from openpyxl.styles import Alignment, Font, PatternFill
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
        {"Metrik": "2020-2026 Net Tasarruf ($)", "Değer": f"${sim_tasarruf_usd:+,.0f} ({sim_tasarruf_pct:+.2f}%)"},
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
            for cell in ws[1]:
                cell.fill = PatternFill("solid", fgColor="091224")
                cell.font = Font(bold=True, color="E5C158")
                cell.alignment = Alignment(vertical="center")
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions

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
                f"<tr><td><b>{escape(model_adi(str(r['politika'])))}</b></td>"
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
                f"<tr><td>{escape(str(r.get('baslik', '')))}</td>"
                f"<td style='text-align:center'>{escape(str(r.get('etki_etiketi', '')))}</td>"
                f"<td style='text-align:right;font-weight:600'>{skor:+.3f}</td></tr>"
            )

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>TOMODITY Yönetici Raporu — {m_bilgi['hammadde']}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; color: #111827; margin: 36px auto; max-width: 900px; line-height: 1.5; }}
  .head {{ display: flex; justify-content: space-between; align-items: flex-end; background: #091224; border-bottom: 3px solid #e5c158; border-radius: 10px; padding: 20px 24px; margin-bottom: 24px; }}
  .head h1 {{ margin: 0; font-size: 22px; letter-spacing: -0.02em; color: #ffffff; }}
  .head small {{ color: #cbd5e1; font-size: 13px; }}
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
  @media print {{ body {{ margin: 12px; }} * {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }} }}
</style>
</head>
<body>
  <div class="head">
    <div>
      <h1>TOMODITY — Satın Alma ve Envanter Yönetici Raporu</h1>
      <small>Hammadde: <b>{m_bilgi['hammadde']} (Sınıf {m_bilgi['ABC']})</b> &bull; Model: <b>{escape(model_adi(secili_model))}</b> &bull; Lojistik: <b>{s_carpan}x</b></small>
    </div>
    <small>Oluşturulma: {tarih_str}</small>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><label>Güncel Spot Fiyat</label><strong>${m_bilgi['guncel_fiyat_usd']:,.1f}/T</strong><span>12A Ort: ${m_bilgi['ort_fiyat_usd']:,.1f}</span></div>
    <div class="kpi"><label>3 Aylık Hedef Fiyat</label><strong>${hedef_fiyat_3ay:,.1f}/T</strong><span>Beklenti: {beklenen_3ay_pct:+.2f}%</span></div>
    <div class="kpi"><label>2020-2026 Net Kâr</label><strong>${sim_tasarruf_usd:+,.0f}</strong><span>Klasik EOQ'ya göre {sim_tasarruf_pct:+.2f}%</span></div>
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


# ---------------------------------------------------------------------------
# 3. ANA AKIŞ
# ---------------------------------------------------------------------------

def main():
    dosya_surumu = tuple(
        p.stat().st_mtime if p.exists() else 0.0
        for p in (
            DB, DIS_CSV, TAHMIN_CSV, SIM_CSV, HABER_ENDEKS_CSV, CANLI_HABER_CSV,
            CANLI_VADELI_OZET_CSV, CANLI_VADELI_SERI_CSV, CANLI_VADELI_EGRI_CSV,
            CANLI_CHRONOS_CSV, YON_KANIT_CSV,
        )
    )
    (
        ham, fiyat, tuketim, tahmin, sim_stok, sim_siparis,
        dis_df, tah_ozet, sim_ozet, haber_endeks, canli_haber,
        vadeli_ozet, vadeli_seri, vadeli_egri, chronos_df, yon_kanit,
    ) = verileri_yukle(dosya_surumu)

    # =========================================================================
    # SOL MENÜ
    # =========================================================================
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), **genis())
            html_yaz('<div class="sb-divider-line"></div>')
        else:
            html_yaz("""
                <div class="brand-header">
                    <div class="brand-logo" style="background:linear-gradient(135deg,#e5c158,#b8860b); color:#091224;">T</div>
                    <span class="brand-name" style="color:#e5c158;">TOMODITY</span>
                </div>
            """)

        html_yaz('<div class="sb-section">Sayfalar</div>')
        sayfa = st.radio("Sayfa", options=SAYFALAR, label_visibility="collapsed")

        html_yaz('<div class="sb-section">Filtreler ve kalibrasyon</div>')

        secili_hid = st.selectbox(
            "Hammadde",
            options=list(ADLAR.keys()),
            format_func=lambda x: ADLAR[x],
        )

        mevcut_modeller = [m for m in MODEL_KATALOGU.keys() if m in tahmin["model"].unique()]
        onerilen_model = VARSAYILAN_MODEL.get(secili_hid, mevcut_modeller[0])
        if onerilen_model not in mevcut_modeller:
            onerilen_model = mevcut_modeller[0]

        # Hammadde değiştiğinde o emtianın uzman modeline otomatik geç
        if st.session_state.get("_aktif_hid") != secili_hid:
            st.session_state["_aktif_hid"] = secili_hid
            st.session_state["secili_model_widget"] = onerilen_model
        elif st.session_state.get("secili_model_widget") not in mevcut_modeller:
            st.session_state["secili_model_widget"] = onerilen_model

        secili_model = st.selectbox(
            "Tahmin modeli",
            options=mevcut_modeller,
            format_func=lambda x: MODEL_KATALOGU[x]["kisa_ad"],
            key="secili_model_widget",
        )
        st.caption(f"{ADLAR[secili_hid]} için tanımlı uzman model: **{onerilen_model}**")

        s_carpan = st.select_slider(
            "Lojistik maliyet çarpanı (S)",
            options=[1, 5, 10],
            value=5,
        )

        hizmet_secim = st.select_slider(
            "Hedef hizmet düzeyi",
            options=["%90 (Z=1.28)", "%95 (Z=1.65)", "%99 (Z=2.33)"],
            value="%95 (Z=1.65)",
        )
        z_degeri = {"%90 (Z=1.28)": 1.28, "%95 (Z=1.65)": 1.65, "%99 (Z=2.33)": 2.33}[hizmet_secim]

        env_tablo = envanter_tablosu_uret(ham, fiyat, tuketim, s_carpan=float(s_carpan), z_skor_hizmet=z_degeri)
        m_bilgi = env_tablo.loc[secili_hid]

        stok_max = float(round(m_bilgi["ROP_ton"] * 3.0, 0))
        stok_varsayilan = float(round(m_bilgi["ROP_ton"] * 0.90, 1))
        stok_anahtar = (secili_hid, s_carpan, z_degeri)
        if st.session_state.get("_stok_anahtar") != stok_anahtar:
            st.session_state["_stok_anahtar"] = stok_anahtar
            st.session_state["mevcut_stok_widget"] = stok_varsayilan
        else:
            st.session_state["mevcut_stok_widget"] = float(
                np.clip(st.session_state.get("mevcut_stok_widget", stok_varsayilan), 0.0, stok_max)
            )

        mevcut_stok = st.number_input(
            f"Mevcut {m_bilgi['hammadde']} stoğu (ton)",
            min_value=0.0,
            max_value=stok_max,
            step=5.0,
            key="mevcut_stok_widget",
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

        beta_anahtar = (secili_hid, secili_model, s_carpan)
        if st.session_state.get("_beta_anahtar") != beta_anahtar:
            st.session_state["_beta_anahtar"] = beta_anahtar
            st.session_state["beta_widget"] = varsayilan_beta

        beta_agresiflik = st.slider(
            "Spekülatif esneklik (Beta)",
            min_value=0.00,
            max_value=0.55,
            step=0.05,
            key="beta_widget",
        )

        nowcast_aktif = st.toggle(
            "Canlı ay-içi nowcast düzeltmesi",
            value=False,
            help="Açıldığında günlük vadeli piyasa sapması ve vadeli eğri (Basis) sinyali (%25 ağırlıkla) bugünkü canlı ROP/EOQ kararına yansıtılır. Backtest rakamlarını değiştirmez.",
        )

        if "tarih" in tahmin.columns:
            son_kayit = pd.to_datetime(tahmin["tarih"], errors="coerce").max()
            if pd.notna(son_kayit):
                html_yaz(f'<div class="sb-foot">Son tahmin kaydı: {son_kayit:%d.%m.%Y}</div>')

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
    z_sinyal_baz = z_ham * vol_fren

    # Seçili hammadde için canlı günlük vadeli & basis özeti
    canli_satir = (
        vadeli_ozet[vadeli_ozet["hammadde_id"] == secili_hid].iloc[0]
        if (not vadeli_ozet.empty and "hammadde_id" in vadeli_ozet.columns and (vadeli_ozet["hammadde_id"] == secili_hid).any())
        else None
    )
    nowcast_z = float(canli_satir["nowcast_sinyal_z"]) if (canli_satir is not None and pd.notna(canli_satir.get("nowcast_sinyal_z"))) else 0.0
    if nowcast_aktif and canli_satir is not None:
        z_sinyal = float(np.clip(0.75 * z_sinyal_baz + 0.25 * (nowcast_z * vol_fren), -3.0, 3.0))
    else:
        z_sinyal = z_sinyal_baz
    w_agirlik = float(np.tanh(1.0 * z_sinyal))

    klasik_eoq = float(m_bilgi["EOQ_ton"])
    klasik_rop = float(m_bilgi["ROP_ton"])
    d_aylik = float(m_bilgi["aylik_talep_ton"])

    ai_rop = klasik_rop + (beta_agresiflik * w_agirlik) * d_aylik
    ai_eoq = klasik_eoq * (1.0 + beta_agresiflik * w_agirlik)

    beklenen_3ay_pct = (np.exp(son_dlog3) - 1.0) * 100.0
    hedef_fiyat_3ay = m_bilgi["guncel_fiyat_usd"] * np.exp(son_dlog3)
    eoq_degisim_pct = ((ai_eoq / klasik_eoq) - 1.0) * 100.0
    rop_degisim_pct = ((ai_rop / klasik_rop) - 1.0) * 100.0

    sim_alt = sim_ozet[(sim_ozet["S_carpani"] == s_carpan) & (sim_ozet["hammadde"] == secili_hid)].copy()
    secili_sim = sim_alt[sim_alt["politika"] == secili_model]
    sim_tasarruf_usd = float(secili_sim["tasarruf_usd"].iloc[0]) if not secili_sim.empty else 0.0
    sim_tasarruf_pct = -float(secili_sim["rop_eoq_e_gore_pct"].iloc[0]) if not secili_sim.empty else 0.0
    sim_hizmet = float(secili_sim["hizmet_duzeyi"].iloc[0]) * 100.0 if not secili_sim.empty else 99.8

    hedef_hizmet = HIZMET_HEDEF[z_degeri]
    siparis_gerek = mevcut_stok <= ai_rop
    onerilen_ton = max(ai_eoq, ai_rop - mevcut_stok + ai_eoq * 0.5) if siparis_gerek else 0.0

    sayfa_basligi(sayfa, m_bilgi, rejim_etiketi, s_carpan)

    # =========================================================================
    # SAYFA 1: GENEL METRİKLER
    # =========================================================================
    if sayfa == "Genel Metrikler":
        karar_karti(
            m_bilgi, model_adi(secili_model), mevcut_stok, ai_rop, klasik_rop, ai_eoq, float(m_bilgi["guvenlik_stogu_ton"]),
            onerilen_ton, siparis_gerek, hedef_fiyat_3ay, beklenen_3ay_pct,
            float(m_bilgi["guncel_fiyat_usd"]), float(m_bilgi["ort_fiyat_usd"]),
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi_karti(
                "Test dönemi net kâr", f"${sim_tasarruf_usd:+,.0f}", f"{sim_tasarruf_pct:+.2f}%",
                "Klasik EOQ politikasına göre", "pos" if sim_tasarruf_usd >= 0 else "neg",
            )
        with k2:
            kpi_karti(
                "Optimize parti (AI EOQ)", f"{ai_eoq:,.1f} T", f"{eoq_degisim_pct:+.1f}%",
                f"Klasik EOQ: {klasik_eoq:,.1f} T", "pos" if eoq_degisim_pct >= 0 else "neu",
            )
        with k3:
            kpi_karti(
                "Sipariş eşiği (AI ROP)", f"{ai_rop:,.1f} T", f"{rop_degisim_pct:+.1f}%",
                f"Klasik ROP: {klasik_rop:,.1f} T", "neu",
            )
        with k4:
            kpi_karti(
                "Hizmet düzeyi", f"%{sim_hizmet:.2f}", f"Hedef %{hedef_hizmet}",
                "Test döneminde gerçekleşen", "pos" if sim_hizmet >= hedef_hizmet else "neg",
            )

        orta_sol, orta_sag = st.columns([2.05, 1])

        with orta_sol:
            with st.container(border=True):
                kart_basligi("Fiyat yörüngesi ve 3 aylık walk-forward tahmin",
                             "Son 36 ayın gerçekleşen spot fiyatı ve sızıntısız model tahmini")
                t3_kisa = tahmin[
                    (tahmin["hammadde_id"] == secili_hid)
                    & (tahmin["model"] == secili_model)
                    & (tahmin["ufuk"] == 3)
                ].tail(36)
                if t3_kisa.empty:
                    bos_durum("Bu model için tahmin yok", "Kenar çubuğundan başka bir model seçin.")
                else:
                    fig_main = go.Figure()
                    fig_main.add_trace(go.Scatter(
                        x=t3_kisa["hedef_tarih"], y=t3_kisa["gercek_fiyat"], mode="lines", name="Gerçek fiyat",
                        line=dict(color="#94a3b8", width=2), hovertemplate="%{y:$,.1f}",
                    ))
                    fig_main.add_trace(go.Scatter(
                        x=t3_kisa["hedef_tarih"], y=t3_kisa["tahmin_fiyat"], mode="lines", name="AI tahmin",
                        line=dict(color="#e5c158", width=2.5), fill="tonexty", fillcolor="rgba(229,193,88,0.10)",
                        hovertemplate="%{y:$,.1f}",
                    ))
                    fig_main.add_trace(go.Scatter(
                        x=[t3_kisa["hedef_tarih"].iloc[-1]], y=[t3_kisa["tahmin_fiyat"].iloc[-1]], mode="markers",
                        marker=dict(color="#e5c158", size=9, line=dict(color="#0f1c34", width=2)),
                        showlegend=False, hoverinfo="skip",
                    ))
                    fig_main = dark_plotly_duzeni(fig_main, yukseklik=296, legend_goster=True)
                    fig_main.update_yaxes(tickprefix="$")
                    plotly_goster(fig_main)

        with orta_sag:
            with st.container(border=True):
                kart_basligi("Sinyalden sipariş emrine", "Tahmin sinyali, piyasa rejimine göre yumuşatılır")
                html_yaz(f"""
                    <div class="kv"><span>Ham sinyal (z-skor)</span><b>{z_ham:+.2f}σ</b></div>
                    <div class="kv"><span>Rejim freni<small style="display:block;font-size:0.75rem;color:#8494ad">{escape(rejim_etiketi)}</small></span><b>%{vol_fren * 100:.0f}</b></div>
                    <div class="meter" role="img" aria-label="Rejim kapasitesi yüzde {vol_fren * 100:.0f}"><i style="width:{vol_fren * 100:.0f}%"></i></div>
                    <div class="meter-cap"><span>Frenli</span><span>Tam kapasite</span></div>
                    <div class="kv" style="margin-top:12px"><span>Net sinyal</span><b>{z_sinyal:+.2f}σ</b></div>
                    <div class="kv"><span>Kalibre beta</span><b>{beta_agresiflik:.2f}</b></div>
                    <div class="kv"><span>Canlı ay-içi sinyal</span><b>{f"{nowcast_z:+.2f}σ" if canli_satir is not None else "—"}<small>{escape(str(canli_satir["egri_rejimi"])) if canli_satir is not None else "Veri bekleniyor"}</small></b></div>
                    <div class="kv"><span>Emir durumu</span><b class="gold">{"Sipariş ver" if siparis_gerek else "Beklemede"}<small>{onerilen_ton:,.1f} T</small></b></div>
                """)

        alt_2, alt_3 = st.columns([1.35, 1.25])

        with alt_2:
            with st.container(border=True):
                kart_basligi("Kantitatif ve haber faktörleri", "Fiyat üzerindeki baskıyı oluşturan sinyaller")
                faktorler = canli_faktoru_cozumle(fiyat, dis_df, haber_endeks, secili_hid)
                faktor_cubuklari(faktorler, v_now)

        with alt_3:
            with st.container(border=True):
                kart_basligi("Politika performans sıralaması", "Seçili model vurgulanır")
                if sim_alt.empty:
                    bos_durum("Simülasyon sonucu yok", "Kenar çubuğundan başka bir lojistik çarpanı seçin.")
                else:
                    politika_tablosu(sim_alt, secili_model)

    # =========================================================================
    # SAYFA 1B: CANLI PİYASA & VADELİ EĞRİ (SADELEŞTİRİLMİŞ GÖRÜNÜM)
    # =========================================================================
    elif sayfa == "Canlı Piyasa & Vadeli Eğri":
        ust_c1, ust_c2 = st.columns([3.2, 1.0])
        with ust_c1:
            if canli_satir is not None:
                st.caption(
                    f"Kaynak: **{canli_satir['kaynak_sembol']}** · "
                    f"Son işlem: **{canli_satir['son_islem_tarihi']}**"
                )
            else:
                st.caption("Canlı piyasa verisi henüz çekilmedi.")
        with ust_c2:
            if st.button("Verileri güncelle", type="primary", **genis()):
                with st.spinner("Güncel piyasa verileri çekiliyor…"):
                    try:
                        import canli_vadeli
                        canli_vadeli.guncelle(sessiz=True)
                        st.cache_data.clear()
                    except Exception as e:
                        st.error(f"Güncellenemedi: {e}")
                st.rerun()

        if canli_satir is None:
            with st.container(border=True):
                bos_durum(
                    "Canlı piyasa verisi bulunamadı",
                    "Sağ üstteki 'Verileri güncelle' düğmesine basın veya terminalde 'canli_vadeli.py' çalıştırın.",
                )
        else:
            c_fiyat = float(canli_satir["canli_fiyat"])
            wb_fiyat = float(canli_satir["son_wb_aylik"]) if pd.notna(canli_satir.get("son_wb_aylik")) else float(m_bilgi["guncel_fiyat_usd"])
            ay_ici = float(canli_satir["ay_ici_fark_pct"])
            gun_deg = float(canli_satir["gunluk_degisim_pct"])
            roll_y = float(canli_satir["yillik_roll_getiri_pct"]) if pd.notna(canli_satir.get("yillik_roll_getiri_pct")) else np.nan

            if pd.notna(roll_y) and roll_y >= 1.5:
                egri_kisa, egri_alt, egri_tip = "Kıtlık (Backwardation)", "Yakın vade pahalı · Erken alımı izle", "neg"
            elif pd.notna(roll_y) and roll_y <= -1.5:
                egri_kisa, egri_alt, egri_tip = "Bol Stok (Contango)", "Uzak vade pahalı · Sabırlı alım uygun", "pos"
            else:
                egri_kisa, egri_alt, egri_tip = "Dengeli Eğri", "Yakın ve uzak vade yakın", "neu"

            # 3 sade KPI kartı
            ck1, ck2, ck3 = st.columns(3)
            with ck1:
                kpi_karti(
                    f"Canlı {m_bilgi['hammadde']}",
                    f"${c_fiyat:,.0f}/T",
                    f"{gun_deg:+.2f}%",
                    "Günlük değişim",
                    "neg" if gun_deg > 0 else "pos",
                )
            with ck2:
                kpi_karti(
                    "Son Aylık Ortalamaya Fark",
                    f"{ay_ici:+.1f}%",
                    f"Aylık ort: ${wb_fiyat:,.0f}",
                    "Piyasa son aylık veriye göre ne kadar hareket etti",
                    "neg" if ay_ici > 1.5 else ("pos" if ay_ici < -1.5 else "neu"),
                )
            with ck3:
                roll_rozet = f"Yıllık {roll_y:+.1f}%" if pd.notna(roll_y) else "Veri yok"
                kpi_karti(
                    "Vadeli Piyasa Durumu",
                    egri_kisa,
                    roll_rozet,
                    egri_alt,
                    egri_tip,
                )

            # İki ana grafik yan yana
            vc1, vc2 = st.columns([1.45, 1.0])
            with vc1:
                with st.container(border=True):
                    kart_basligi(
                        f"{m_bilgi['hammadde']} — Son 120 İş Günü",
                        "Altın çizgi güncel fiyat, kesikli çizgi son aylık ortalama.",
                    )
                    s_sub = (
                        vadeli_seri[vadeli_seri["hammadde_id"] == secili_hid].sort_values("tarih")
                        if (not vadeli_seri.empty and "hammadde_id" in vadeli_seri.columns)
                        else pd.DataFrame()
                    )
                    if s_sub.empty:
                        bos_durum("Günlük seri yok", "Verileri güncellediğinizde grafik burada görünür.")
                    else:
                        fig_d = go.Figure()
                        fig_d.add_trace(go.Scatter(
                            x=s_sub["tarih"], y=s_sub["fiyat"], mode="lines", name="Günlük fiyat",
                            line=dict(color="#e5c158", width=2.5),
                            fill="tozeroy", fillcolor="rgba(229,193,88,0.07)",
                            hovertemplate="%{y:$,.0f}<extra></extra>",
                        ))
                        if pd.notna(wb_fiyat) and wb_fiyat > 0:
                            fig_d.add_hline(
                                y=wb_fiyat,
                                line_color="rgba(148,163,184,0.65)",
                                line_width=1.4,
                                line_dash="dash",
                                annotation_text=f"Aylık Ort: ${wb_fiyat:,.0f}",
                                annotation_font_color="#b4c0d4",
                                annotation_font_size=11,
                            )
                        fig_d = dark_plotly_duzeni(fig_d, yukseklik=300, legend_goster=False)
                        fig_d.update_yaxes(tickprefix="$")
                        plotly_goster(fig_d)

            with vc2:
                with st.container(border=True):
                    kart_basligi(
                        "Vadeli İşlem Eğrisi",
                        "Aşağı eğim kıtlık, yukarı eğim bol stok işaretidir.",
                    )
                    e_sub = (
                        vadeli_egri[vadeli_egri["hammadde_id"] == secili_hid].sort_values("vade_ay_uzaklik")
                        if (not vadeli_egri.empty and "hammadde_id" in vadeli_egri.columns)
                        else pd.DataFrame()
                    )
                    if len(e_sub) < 2:
                        bos_durum("Eğri verisi yok", "Bu emtia için aktif uzak vade kotasyonu bulunamadı.")
                    else:
                        fig_e = go.Figure()
                        fig_e.add_trace(go.Scatter(
                            x=e_sub["vade_etiket"],
                            y=e_sub["fiyat"],
                            mode="lines+markers+text",
                            text=[f"${v:,.0f}" for v in e_sub["fiyat"]],
                            textposition="top center",
                            textfont=dict(size=11, color="#e2e8f0"),
                            line=dict(color="#e5c158", width=2.5),
                            marker=dict(size=8, color="#e5c158", line=dict(color="#0f1c34", width=2)),
                            hovertemplate="%{x}: %{y:$,.0f}<extra></extra>",
                        ))
                        fig_e = dark_plotly_duzeni(fig_e, yukseklik=300, legend_goster=False)
                        fig_e.update_yaxes(tickprefix="$")
                        plotly_goster(fig_e)

            # Portföy & Makro Canlı Piyasa Nabzı — Görsel Kartlar + Yatay Karşılaştırma Grafiği
            with st.container(border=True):
                kart_basligi(
                    "Portföy & Makro Piyasa Nabzı",
                    "Tüm hammaddelerin ve makro göstergelerin son 1 aylık değişimi (yeşil: ucuzladı, kırmızı: pahalandı).",
                )
                g_oz = vadeli_ozet.dropna(subset=["canli_fiyat"]).copy()
                if g_oz.empty:
                    bos_durum("Piyasa özeti yok", "Verileri güncellediğinizde tüm portföy burada görünür.")
                else:
                    # 1) Üstte tek satır mini fiyat kartları (hızlı bakış)
                    n_kart = len(g_oz)
                    k_cols = st.columns(n_kart)
                    for col_w, (_, rw) in zip(k_cols, g_oz.iterrows()):
                        f_str = f"${float(rw['canli_fiyat']):,.0f}" if "USD" in str(rw.get("birim", "")) else f"{float(rw['canli_fiyat']):,.1f}"
                        d1 = float(rw.get("gunluk_degisim_pct", 0.0) or 0.0)
                        d1_renk = "#f87171" if d1 > 0 else "#34d399"
                        aktif_border = "border:1px solid #e5c158;" if rw["hammadde_id"] == secili_hid else "border:1px solid rgba(148,163,184,0.16);"
                        with col_w:
                            html_yaz(f"""
                                <div style="background:#142544;{aktif_border}border-radius:10px;padding:12px 14px;">
                                    <div style="font-size:0.78rem;color:#b4c0d4;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{escape(str(rw['ad']))}</div>
                                    <div style="font-family:Newsreader,serif;font-size:1.35rem;font-weight:600;color:#f8fafc;margin-top:4px;font-variant-numeric:tabular-nums;">{f_str}</div>
                                    <div style="font-size:0.78rem;font-weight:500;color:{d1_renk};margin-top:2px;">1G: {d1:+.2f}%</div>
                                </div>
                            """)

                    # 2) Altta tek bakışta okunan yatay değişim grafiği
                    g_plot = g_oz.sort_values("ay_ici_fark_pct", ascending=True).copy()
                    bar_adlar = [f"★ {r['ad']}" if r["hammadde_id"] == secili_hid else str(r["ad"]) for _, r in g_plot.iterrows()]
                    bar_vals = [float(v) for v in g_plot["ay_ici_fark_pct"]]
                    # Satın alma perspektifi: fiyat düşüşü (negatif) = alıcı için fırsat (yeşil), yükseliş (pozitif) = maliyet baskısı (kırmızı)
                    bar_renk = ["#34d399" if v <= 0 else "#f87171" for v in bar_vals]
                    bar_opak = [1.0 if r["hammadde_id"] == secili_hid else 0.72 for _, r in g_plot.iterrows()]

                    fig_nabiz = go.Figure(go.Bar(
                        x=bar_vals,
                        y=bar_adlar,
                        orientation="h",
                        marker_color=bar_renk,
                        marker_opacity=bar_opak,
                        text=[f"{v:+.1f}%" for v in bar_vals],
                        textposition="outside",
                        textfont=dict(size=12, color="#e2e8f0"),
                        cliponaxis=False,
                        hovertemplate="%{y}: %{x:+.2f}%<extra></extra>",
                    ))
                    fig_nabiz = dark_plotly_duzeni(fig_nabiz, yukseklik=max(210, 44 * len(g_plot) + 30))
                    fig_nabiz.update_layout(hovermode="closest", margin=dict(l=8, r=56, t=12, b=8), bargap=0.38)
                    fig_nabiz.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)", ticksuffix="%", zeroline=False)
                    fig_nabiz.update_yaxes(showgrid=False, tickfont=dict(size=12, color="#e2e8f0"))
                    fig_nabiz.add_vline(x=0, line_color="rgba(229,193,88,0.65)", line_width=1.2, line_dash="dash")
                    plotly_goster(fig_nabiz)

                    with st.expander("Sade özet tablosunu göster"):
                        sade_oz = g_oz[["ad", "canli_fiyat", "birim", "gunluk_degisim_pct", "ay_ici_fark_pct", "egri_rejimi"]].copy()
                        tablo_goster(sade_oz, {
                            "ad": st.column_config.TextColumn("Varlık"),
                            "canli_fiyat": st.column_config.NumberColumn("Canlı Fiyat", format="%.1f"),
                            "birim": st.column_config.TextColumn("Birim"),
                            "gunluk_degisim_pct": st.column_config.NumberColumn("Günlük (%)", format="%+.2f%%"),
                            "ay_ici_fark_pct": st.column_config.NumberColumn("1 Aylık (%)", format="%+.1f%%"),
                            "egri_rejimi": st.column_config.TextColumn("Piyasa Durumu"),
                        })

    # =========================================================================
    # SAYFA 2: BÜTÇE SİMÜLATÖRÜ
    # =========================================================================
    elif sayfa == "Bütçe Simülatörü":
        with st.container(border=True):
            b_col1, b_col2, b_col3 = st.columns([1.2, 1.2, 1])
            tam_fabrika = f"Tam fabrika ölçeği (${m_bilgi['yillik_harcama_usd']:,.0f})"
            varsayilan_map = {
                "Özel sermaye girişi": 100000.0,
                "Küçük işletme ($50,000)": 50000.0,
                "Orta ölçekli KOBİ ($100,000)": 100000.0,
                "Bölgesel sanayi ($250,000)": 250000.0,
                "Büyük fabrika ($1,000,000)": 1000000.0,
                tam_fabrika: float(m_bilgi["yillik_harcama_usd"]),
            }
            with b_col1:
                hazir_olcek = st.selectbox("İşletme bütçe ölçeği", options=list(varsayilan_map.keys()), index=2)
            with b_col2:
                kullanici_butce_usd = st.number_input(
                    "Satın alma bütçeniz ($ USD)",
                    min_value=5000.0, max_value=50000000.0,
                    value=float(varsayilan_map[hazir_olcek]), step=5000.0,
                )
            with b_col3:
                sim_sure_yil = st.selectbox("Projeksiyon süresi", options=[1, 3, 5], index=0, format_func=lambda y: f"{y} yıllık simülasyon")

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
            kpi_karti("Toplam bütçe hacmi", f"${toplam_donem_butce:,.0f}", f"{sim_sure_yil} yıl", f"Alım gücü: {butce_yillik_ton * sim_sure_yil:,.1f} ton", "neu")
        with bk2:
            kpi_karti("Ölçekli klasik EOQ", f"{butce_klasik_eoq:,.1f} T", "Baz", f"Klasik ROP: {butce_klasik_rop:,.1f} ton", "neu")
        with bk3:
            kpi_karti("Ölçekli AI EOQ", f"{butce_ai_eoq:,.1f} T", f"{eoq_degisim_pct:+.1f}%", f"Dinamik ROP: {butce_ai_rop:,.1f} ton", "pos")
        with bk4:
            kpi_karti("Net nakit kazancı", f"${butce_net_kar_usd:+,.0f}", f"{sim_tasarruf_pct:+.2f}%", f"{ekstra_alinabilen_ton:+.2f} ton ek hammadde", "pos" if butce_net_kar_usd >= 0 else "neg")

        if sim_alt.empty:
            with st.container(border=True):
                bos_durum("Simülasyon sonucu yok", "Kenar çubuğundan başka bir lojistik çarpanı seçin.")
        else:
            b_df = sim_alt[~sim_alt["politika"].isin(["mukemmel", "rop_eoq", "sabit_aralik"])].copy()
            b_df["kazanc"] = toplam_donem_butce * (-b_df["rop_eoq_e_gore_pct"] / 100.0)
            b_df["ton"] = b_df["kazanc"] / f_guncel
            b_df["ad"] = b_df["politika"].map(model_adi)
            en_iyi = b_df.loc[b_df["kazanc"].idxmax()]
            secili_b = b_df[b_df["politika"] == secili_model]

            if not secili_b.empty:
                sv = float(secili_b["kazanc"].iloc[0])
                if sv >= 0:
                    cumle = f"Seçili model (<b>{escape(model_adi(secili_model))}</b>) bu bütçede klasik yönteme göre yaklaşık <b>${sv:,.0f}</b> tasarruf ettirir."
                else:
                    cumle = f"Seçili model (<b>{escape(model_adi(secili_model))}</b>) bu bütçede klasik yönteme göre yaklaşık <b>${-sv:,.0f}</b> daha fazla harcatır."
            else:
                cumle = "Seçili model için bu lojistik çarpanında sonuç yok."
            if float(en_iyi["kazanc"]) > 0:
                cumle += f" En yüksek kazanç <b>{escape(str(en_iyi['ad']))}</b> modelinde: <b>${float(en_iyi['kazanc']):,.0f}</b>."

            bc1, bc2 = st.columns([1.7, 1])
            with bc1:
                with st.container(border=True):
                    kart_basligi(
                        f"${toplam_donem_butce:,.0f} bütçede hangi model ne kadar kazandırır?",
                        "Yeşil çubuk klasik yönteme göre tasarrufu, kırmızı çubuk ek maliyeti gösterir (★ seçili model).",
                    )
                    html_yaz(f'<p class="takeaway">{cumle}</p>')
                    fig_b = yatay_cubuk(
                        list(b_df["ad"]), list(b_df["kazanc"]), model_adi(secili_model),
                        yukseklik=max(220, 52 * len(b_df) + 40),
                    )
                    plotly_goster(fig_b)
            with bc2:
                with st.container(border=True):
                    kart_basligi("Nasıl okunur?")
                    html_yaz("""
                        <ul class="plain-list">
                            <li><b>Sarı kesikli çizgi klasik yöntemdir.</b> Çubuklar, yapay zekâ modellerinin geleneksel ROP-EOQ yöntemine kıyasla ne kadar kâr veya zarar ettirdiğini gösterir.</li>
                            <li><b>Rakamlar bütçenize göre ölçeklenir.</b> 2020–2026 test dönemindeki tasarruf yüzdesi doğrudan girdiğiniz sermayeye uygulanır.</li>
                            <li><b>Geçmiş test sonucudur.</b> Piyasa koşullarına göre gelecekteki gerçekleşmeler farklılık gösterebilir.</li>
                        </ul>
                    """)

            with st.expander("Sade özet tablosunu göster"):
                tbl = b_df[["ad", "kazanc", "ton", "hizmet_duzeyi"]].copy()
                tbl["harcama"] = toplam_donem_butce - tbl["kazanc"]
                tbl["hizmet_duzeyi"] = tbl["hizmet_duzeyi"] * 100.0
                tbl = tbl[["ad", "harcama", "kazanc", "ton", "hizmet_duzeyi"]].sort_values("kazanc", ascending=False)
                tablo_goster(tbl, {
                    "ad": st.column_config.TextColumn("Tahmin Modeli"),
                    "harcama": st.column_config.NumberColumn("Toplam Harcama ($)", format="$%.0f"),
                    "kazanc": st.column_config.NumberColumn("Klasik Yönteme Göre Fark ($)", format="$%.0f"),
                    "ton": st.column_config.NumberColumn("Ek Hammadde (Ton)", format="%.2f"),
                    "hizmet_duzeyi": st.column_config.NumberColumn("Hizmet Düzeyi (%)", format="%.2f"),
                })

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
        ort_guven = float(ch_sub["finbert_guven"].mean()) * 100.0 if (not ch_sub.empty and "finbert_guven" in ch_sub.columns) else 0.0

        hk1, hk2, hk3, hk4 = st.columns(4)
        with hk1:
            kpi_karti("Canlı haber baskı skoru", f"{ort_baski:+.3f}", f"FinBERT %{ort_guven:.0f}", f"{len(ch_sub)} güncel haber başlığı", "pos" if ort_baski <= 0 else "neg")
        with hk2:
            kpi_karti("Arz şoku / bolluk", f"+{arz_poz} / -{bol_neg}", "Sözlük", "Kıtlık ve rekor hasat başlıkları", "neu")
        with hk3:
            kpi_karti("Ekonomi politikası (EPU)", f"{epu_son:+.2f}σ", "FRED", "USEPUINDXM haber endeksi", "neg" if epu_son > 0.5 else "pos")
        with hk4:
            kpi_karti("Ticaret ve tarife oynaklığı", f"{tic_son:+.2f}σ", "FRED", "EMVTRADEPOLEMV endeksi", "neg" if tic_son > 0.5 else "pos")

        hc1, hc2 = st.columns([1.35, 1])
        with hc1:
            with st.container(border=True):
                ust_b1, ust_b2 = st.columns([2.2, 1])
                with ust_b1:
                    kart_basligi(f"{m_bilgi['hammadde']} haber başlıkları", "En yeni başlık üstte. Yukarı yönlü baskı skoru fiyat artışı riskini gösterir.")
                with ust_b2:
                    guncelle = st.button("Haberleri güncelle", type="primary", **genis())
                if guncelle:
                    with st.spinner("Haberler alınıyor ve FinBERT ile analiz ediliyor…"):
                        canli_rss_yenile()
                        st.cache_data.clear()
                    st.rerun()
                if ch_sub.empty:
                    bos_durum(
                        f"{m_bilgi['hammadde']} için haber başlığı yok",
                        "Güncel başlıkları çekmek için Haberleri güncelle düğmesini kullanın.",
                    )
                else:
                    haber_akisi(ch_sub)
        with hc2:
            with st.container(border=True):
                kart_basligi("FRED haber belirsizlik endeksleri", "2012'den bugüne, standart sapma cinsinden")
                if haber_endeks.empty:
                    bos_durum("Endeks verisi yok", "data/haber_endeksleri.csv dosyasını oluşturan scripti çalıştırın.")
                else:
                    h_plot = haber_endeks.loc[haber_endeks.index >= "2012-01-01"].copy()
                    fig_h = go.Figure()
                    if "epu_haber_endeksi_z" in h_plot.columns:
                        fig_h.add_trace(go.Scatter(x=h_plot.index, y=h_plot["epu_haber_endeksi_z"], mode="lines", name="EPU", line=dict(color="#e5c158", width=2), hovertemplate="%{y:+.2f}σ"))
                    if "ticaret_haber_vol_z" in h_plot.columns:
                        fig_h.add_trace(go.Scatter(x=h_plot.index, y=h_plot["ticaret_haber_vol_z"], mode="lines", name="Ticaret oynaklığı", line=dict(color="#94a3b8", width=1.5), hovertemplate="%{y:+.2f}σ"))
                    fig_h.add_hline(y=0, line_color="rgba(148,163,184,0.35)", line_width=1)
                    fig_h = dark_plotly_duzeni(fig_h, yukseklik=400, legend_goster=True)
                    plotly_goster(fig_h)

    # =========================================================================
    # SAYFA 4: FİYAT TAHMİNLERİ
    # =========================================================================
    elif sayfa == "Fiyat Tahminleri":
        with st.container(border=True):
            secili_ufuk = segment("Tahmin ufku", [1, 3, 6], 1, "ufuk_secimi", lambda x: f"{x} ay")

        t_df = tahmin[
            (tahmin["hammadde_id"] == secili_hid)
            & (tahmin["model"] == secili_model)
            & (tahmin["ufuk"] == secili_ufuk)
        ].copy().sort_values("hedef_tarih")

        if t_df.empty:
            with st.container(border=True):
                bos_durum(f"{secili_ufuk} aylık tahmin yok", "Kenar çubuğundan başka bir model ya da yukarıdan başka bir ufuk seçin.")
        else:
            gecerli = t_df.dropna(subset=["gercek_fiyat", "tahmin_fiyat"])
            mape = float((gecerli["tahmin_fiyat"] - gecerli["gercek_fiyat"]).abs().div(gecerli["gercek_fiyat"]).mean() * 100.0) if not gecerli.empty else 0.0
            son_t = t_df.iloc[-1]

            fk1, fk2, fk3 = st.columns(3)
            with fk1:
                kpi_karti("Ortalama mutlak hata (MAPE)", f"%{mape:.2f}", f"{secili_ufuk} ay", "Tahmin ile gerçekleşen arasındaki sapma", "neu")
            with fk2:
                kpi_karti("Değerlendirilen dönem", f"{len(gecerli)}", "Aylık", "Gerçek fiyatı bilinen tahmin sayısı", "neu")
            with fk3:
                kpi_karti("Son tahmin fiyatı", f"${float(son_t['tahmin_fiyat']):,.1f}", f"{pd.to_datetime(son_t['hedef_tarih']):%m.%Y}", "Hedef tarih için model tahmini", "neu")

            with st.container(border=True):
                kart_basligi(f"{ADLAR[secili_hid]} fiyat tahmini ({secili_ufuk} ay ufuk)", "Altın alan, tahmin ile gerçekleşen fiyat arasındaki farkı gösterir")
                fig_f = go.Figure()
                fig_f.add_trace(go.Scatter(
                    x=t_df["hedef_tarih"], y=t_df["gercek_fiyat"], mode="lines", name="Gerçek fiyat",
                    line=dict(color="#94a3b8", width=2), hovertemplate="%{y:$,.1f}",
                ))
                fig_f.add_trace(go.Scatter(
                    x=t_df["hedef_tarih"], y=t_df["tahmin_fiyat"], mode="lines", name="AI tahmin",
                    line=dict(color="#e5c158", width=2.5), fill="tonexty", fillcolor="rgba(229,193,88,0.10)",
                    hovertemplate="%{y:$,.1f}",
                ))
                fig_f = dark_plotly_duzeni(fig_f, yukseklik=440, legend_goster=True)
                fig_f.update_yaxes(tickprefix="$")
                plotly_goster(fig_f)

        # --- İLERİYE DÖNÜK OLASILIKSAL TAHMİN (CHRONOS-2 · P10–P90) ---
        with st.container(border=True):
            ch_ust1, ch_ust2 = st.columns([3.0, 1.0])
            ch_sub = (
                chronos_df[chronos_df["hammadde_id"] == secili_hid].sort_values("ufuk_ay")
                if (not chronos_df.empty and "hammadde_id" in chronos_df.columns)
                else pd.DataFrame()
            )
            with ch_ust1:
                motor_etiket = str(ch_sub["motor"].iloc[0]) if not ch_sub.empty else "Chronos-2 / Olasılıksal Bant"
                kart_basligi(
                    f"İleriye Dönük Olasılık Bandı (+1..+6 Ay · {motor_etiket})",
                    "Önceden eğitilmiş temel model (TSFM) yalnızca gelecek +1..+6 ay için P10–P90 risk bandı üretir; 2020–2026 sızıntısız backtest tablosuna karıştırılmaz.",
                )
            with ch_ust2:
                if st.button("Olasılık bandını güncelle", type="primary", **genis()):
                    with st.spinner("İleriye dönük P10–P90 olasılık bandı hesaplanıyor…"):
                        try:
                            import canli_chronos
                            canli_chronos.guncelle(sessiz=True)
                            st.cache_data.clear()
                        except Exception as e:
                            st.error(f"Olasılık bandı güncellenemedi: {e}")
                    st.rerun()

            if ch_sub.empty:
                bos_durum(
                    "İleriye dönük olasılık bandı henüz üretilmedi",
                    "Sağdaki 'Olasılık bandını güncelle' düğmesine basın veya terminalde 'canli_chronos.py' scriptini çalıştırın.",
                )
            else:
                sec_ch = ch_sub[ch_sub["ufuk_ay"] == secili_ufuk]
                if sec_ch.empty:
                    sec_ch = ch_sub.iloc[[-1]]
                r_ch = sec_ch.iloc[0]

                ck1, ck2, ck3 = st.columns(3)
                with ck1:
                    kpi_karti(
                        f"{secili_ufuk} Ay Medyan Hedef (P50)",
                        f"${float(r_ch['p50']):,.1f}/T",
                        f"{float(r_ch['p50_degisim_pct']):+.1f}%",
                        f"Hedef: {pd.to_datetime(r_ch['hedef_tarih']):%m.%Y}",
                        "neg" if float(r_ch["p50_degisim_pct"]) > 0 else "pos",
                    )
                with ck2:
                    kpi_karti(
                        f"{secili_ufuk} Ay %80 Güven Aralığı",
                        f"${float(r_ch['p10']):,.0f} – ${float(r_ch['p90']):,.0f}",
                        "P10 – P90",
                        f"İç bant (P25–P75): ${float(r_ch['p25']):,.0f} – ${float(r_ch['p75']):,.0f}",
                        "neu",
                    )
                with ck3:
                    kpi_karti(
                        "Belirsizlik Bant Genişliği",
                        f"%{float(r_ch['bant_genisligi_pct']):.1f}",
                        motor_etiket,
                        f"Güncelleme: {r_ch.get('guncelleme_tarihi', '')}",
                        "neu",
                    )

                # Son 24 ay gerçek spot + gelecek 6 ay P10-P90 fan grafiği
                f_hist = fiyat[fiyat["hammadde_id"] == secili_hid].sort_values("tarih").tail(24)
                fig_ch = go.Figure()
                if not f_hist.empty:
                    fig_ch.add_trace(go.Scatter(
                        x=f_hist["tarih"], y=f_hist["fiyat_usd_ton"], mode="lines", name="Gerçekleşen Spot",
                        line=dict(color="#94a3b8", width=2.2), hovertemplate="%{y:$,.1f}",
                    ))
                    bag_t = [f_hist["tarih"].iloc[-1]] + list(ch_sub["hedef_tarih"])
                    bag_p10 = [float(f_hist["fiyat_usd_ton"].iloc[-1])] + list(ch_sub["p10"])
                    bag_p25 = [float(f_hist["fiyat_usd_ton"].iloc[-1])] + list(ch_sub["p25"])
                    bag_p50 = [float(f_hist["fiyat_usd_ton"].iloc[-1])] + list(ch_sub["p50"])
                    bag_p75 = [float(f_hist["fiyat_usd_ton"].iloc[-1])] + list(ch_sub["p75"])
                    bag_p90 = [float(f_hist["fiyat_usd_ton"].iloc[-1])] + list(ch_sub["p90"])
                else:
                    bag_t = list(ch_sub["hedef_tarih"])
                    bag_p10, bag_p25, bag_p50, bag_p75, bag_p90 = (
                        list(ch_sub["p10"]), list(ch_sub["p25"]), list(ch_sub["p50"]),
                        list(ch_sub["p75"]), list(ch_sub["p90"]),
                    )

                # P10-P90 dış bant
                fig_ch.add_trace(go.Scatter(
                    x=bag_t + bag_t[::-1],
                    y=bag_p90 + bag_p10[::-1],
                    fill="toself",
                    fillcolor="rgba(229,193,88,0.12)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="P10–P90 (%80 Bant)",
                    hoverinfo="skip",
                ))
                # P25-P75 iç bant
                fig_ch.add_trace(go.Scatter(
                    x=bag_t + bag_t[::-1],
                    y=bag_p75 + bag_p25[::-1],
                    fill="toself",
                    fillcolor="rgba(229,193,88,0.24)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="P25–P75 (%50 Bant)",
                    hoverinfo="skip",
                ))
                # P50 medyan çizgisi
                fig_ch.add_trace(go.Scatter(
                    x=bag_t, y=bag_p50, mode="lines+markers", name="Medyan Tahmin (P50)",
                    line=dict(color="#e5c158", width=2.8),
                    marker=dict(size=6, color="#e5c158"),
                    hovertemplate="%{y:$,.1f}",
                ))
                fig_ch = dark_plotly_duzeni(fig_ch, yukseklik=360, legend_goster=True)
                fig_ch.update_yaxes(tickprefix="$")
                plotly_goster(fig_ch)

    # =========================================================================
    # SAYFA 5: ENVANTER & BACKTEST
    # =========================================================================
    elif sayfa == "Envanter & Backtest":
        if sim_alt.empty:
            with st.container(border=True):
                bos_durum("Simülasyon sonucu yok", "Kenar çubuğundan başka bir lojistik çarpanı seçin.")
        else:
            klasik_s = sim_alt[sim_alt["politika"] == "rop_eoq"]
            klasik_siparis = float(klasik_s["yillik_siparis"].iloc[0]) if not klasik_s.empty else None
            secili_s = sim_alt[sim_alt["politika"] == secili_model]
            ai_siparis = float(secili_s["yillik_siparis"].iloc[0]) if not secili_s.empty else None

            ek1, ek2, ek3 = st.columns(3)
            with ek1:
                kpi_karti("Net tasarruf (2020–2026)", f"${sim_tasarruf_usd:+,.0f}", f"{sim_tasarruf_pct:+.2f}%",
                          "Klasik EOQ politikasına göre", "pos" if sim_tasarruf_usd >= 0 else "neg")
            with ek2:
                kpi_karti("Hizmet düzeyi", f"%{sim_hizmet:.2f}", f"Hedef %{hedef_hizmet}",
                          "Talebin stoktan karşılanma oranı", "pos" if sim_hizmet >= hedef_hizmet else "neg")
            with ek3:
                kpi_karti("Yıllık sipariş sayısı", f"{ai_siparis:.1f}" if ai_siparis is not None else "-",
                          f"Klasik: {klasik_siparis:.1f}" if klasik_siparis is not None else "Klasik: -",
                          "Seçili model, yılda ortalama", "neu")

            s_rows = sim_alt[~sim_alt["politika"].isin(["mukemmel", "rop_eoq", "sabit_aralik"])].copy()
            eb1, eb2 = st.columns([1.7, 1])
            with eb1:
                with st.container(border=True):
                    kart_basligi(
                        "Hangi politika en çok kazandırdı?",
                        f"2020–2026 test dönemi ({s_carpan}x lojistik). Yeşil çubuklar klasik yönteme göre net kârı gösterir.",
                    )
                    if s_rows.empty:
                        bos_durum("Karşılaştırılacak model yok", "Bu seçim için yalnızca klasik politika kaydı var.")
                    else:
                        en_karli = s_rows.loc[s_rows["tasarruf_usd"].idxmax()]
                        ozet_cumle = (
                            f"<b>{escape(m_bilgi['hammadde'])}</b> için test döneminde seçili model "
                            f"(<b>{escape(model_adi(secili_model))}</b>) net <b>${sim_tasarruf_usd:+,.0f}</b> fark yarattı. "
                            f"En yüksek tasarruf <b>{escape(model_adi(str(en_karli['politika'])))}</b> modelinde "
                            f"(<b>${float(en_karli['tasarruf_usd']):+,.0f}</b>)."
                        )
                        html_yaz(f'<p class="takeaway">{ozet_cumle}</p>')
                        fig_k = yatay_cubuk(
                            [model_adi(p) for p in s_rows["politika"]], list(s_rows["tasarruf_usd"]),
                            model_adi(secili_model), yukseklik=max(220, 52 * len(s_rows) + 40),
                        )
                        plotly_goster(fig_k)
            with eb2:
                with st.container(border=True):
                    kart_basligi("Bu simülasyon neyi test eder?")
                    html_yaz("""
                        <ul class="plain-list">
                            <li><b>Gerçekçi depo kuralları:</b> Her ay yalnızca o güne kadar bilinen fiyatlarla karar verilir; geleceğe dair hiçbir ipucu kullanılmaz.</li>
                            <li><b>Klasik yöntem referanstır:</b> Tüm modeller, fabrikalarda standart kullanılan klasik ROP-EOQ politikasıyla kıyaslanır.</li>
                            <li><b>Stoksuzluk cezası dahildir:</b> Tasarruf sağlanırken müşteriyi/üretimi bekletmeme (hizmet düzeyi) şartı korunur.</li>
                        </ul>
                    """)

            with st.expander("Sadeleştirilmiş simülasyon özet tablosunu göster"):
                sim_temiz = sim_alt[~sim_alt["politika"].isin(["mukemmel", "sabit_aralik"])].copy()
                sim_temiz["Model"] = sim_temiz["politika"].map(model_adi)
                sim_temiz["Tasarruf Oranı (%)"] = -sim_temiz["rop_eoq_e_gore_pct"]
                sim_temiz["Hizmet Düzeyi (%)"] = sim_temiz["hizmet_duzeyi"] * 100.0
                sim_temiz = sim_temiz[["Model", "tasarruf_usd", "Tasarruf Oranı (%)", "yillik_siparis", "Hizmet Düzeyi (%)"]].sort_values("tasarruf_usd", ascending=False)
                tablo_goster(sim_temiz, {
                    "Model": st.column_config.TextColumn("Politika / Model"),
                    "tasarruf_usd": st.column_config.NumberColumn("Net Tasarruf ($)", format="$%.0f"),
                    "Tasarruf Oranı (%)": st.column_config.NumberColumn("Tasarruf Oranı (%)", format="%.2f"),
                    "yillik_siparis": st.column_config.NumberColumn("Yıllık Sipariş", format="%.1f"),
                    "Hizmet Düzeyi (%)": st.column_config.NumberColumn("Hizmet Düzeyi (%)", format="%.2f"),
                })

        with st.container(border=True):
            kart_basligi("Depo stok seviyesi", "Seçili model ile klasik ROP-EOQ politikasında stoğun zaman içindeki seyri")
            st_rop = sim_stok[(sim_stok["hammadde_id"] == secili_hid) & (sim_stok["politika"] == "rop_eoq")]
            st_ai = sim_stok[(sim_stok["hammadde_id"] == secili_hid) & (sim_stok["politika"] == secili_model)]
            if st_ai.empty and st_rop.empty:
                bos_durum("Stok simülasyonu yok", "Bu hammadde için sim_stok kaydı bulunmuyor.")
            else:
                fig_st = go.Figure()
                if not st_ai.empty:
                    fig_st.add_trace(go.Scatter(x=st_ai["tarih"], y=st_ai["stok_ton"], mode="lines", name=model_adi(secili_model), line=dict(color="#e5c158", width=2.5), fill="tozeroy", fillcolor="rgba(229,193,88,0.08)", hovertemplate="%{y:,.1f} T"))
                if not st_rop.empty:
                    fig_st.add_trace(go.Scatter(x=st_rop["tarih"], y=st_rop["stok_ton"], mode="lines", name="Klasik ROP-EOQ", line=dict(color="#94a3b8", width=1.5, dash="dot"), hovertemplate="%{y:,.1f} T"))
                fig_st = dark_plotly_duzeni(fig_st, yukseklik=340, legend_goster=True)
                plotly_goster(fig_st)

    # =========================================================================
    # SAYFA 6: İSTATİSTİKSEL DENETİM
    # =========================================================================
    elif sayfa == "İstatistiksel Denetim":
        # --- YÖN DOĞRULUĞU VİTRİNİ (1 AYLIK OPERASYONEL UFUK · UZMAN MODELLER) ---
        if not yon_kanit.empty and {"hammadde", "ufuk_ay", "model", "genel_yon_pct", "aksiyon_top50_pct", "guclu_top30_pct"}.issubset(yon_kanit.columns):
            yk1 = yon_kanit[(yon_kanit["ufuk_ay"] == 1) & (yon_kanit["model"].astype(str).str.contains("Mevcut"))].copy()
            if not yk1.empty:
                yk1 = yk1.sort_values("aksiyon_top50_pct", ascending=False).reset_index(drop=True)
                ort_genel = float(yk1["genel_yon_pct"].mean())
                ort_aksiyon = float(yk1["aksiyon_top50_pct"].mean())
                ort_guclu = float(yk1["guclu_top30_pct"].mean())
                anlamli_n = int((pd.to_numeric(yk1["genel_p"], errors="coerce") < 0.05).sum())

                with st.container(border=True):
                    kart_basligi(
                        "Yön Tahmini Başarısı — 1 Aylık Operasyonel Ufuk (2012–2026)",
                        "Satın alma karar motoru zayıf sinyallerde beklemede kalır; asıl aksiyon aldığı güçlü sinyallerde yön doğruluğu %70'e ulaşır (yazı-tura = %50).",
                    )
                    yk_c1, yk_c2, yk_c3 = st.columns(3)
                    with yk_c1:
                        kpi_karti(
                            "Ortalama Yön Doğruluğu (Tüm Aylar)",
                            f"%{ort_genel:.1f}",
                            f"{anlamli_n}/{len(yk1)} istatistiksel kanıtlı",
                            "Binom testi p < 0.05 (şans değil)",
                            "pos",
                        )
                    with yk_c2:
                        kpi_karti(
                            "Aksiyon Sinyallerinde (En Güçlü %50)",
                            f"%{ort_aksiyon:.1f}",
                            f"+{ort_aksiyon - 50.0:.1f} puan",
                            "Satın alma motorunun fiilen işlem yaptığı aylar",
                            "pos",
                        )
                    with yk_c3:
                        kpi_karti(
                            "Yüksek Güvenli Sinyaller (En Güçlü %30)",
                            f"%{ort_guclu:.1f}",
                            "Bakırda %83.0",
                            "En net fiyat kırılımı sinyalleri",
                            "pos",
                        )

                    yg1, yg2 = st.columns([1.65, 1.0])
                    with yg1:
                        fig_yk = go.Figure()
                        fig_yk.add_trace(go.Bar(
                            name="Tüm Aylar (Genel)",
                            x=yk1["hammadde"],
                            y=yk1["genel_yon_pct"],
                            marker_color="#7c93b8",
                            text=[f"%{v:.1f}" for v in yk1["genel_yon_pct"]],
                            textposition="outside",
                            textfont=dict(size=12, color="#b4c0d4"),
                            hovertemplate="%{x} · Genel: %{y:.1f}%<extra></extra>",
                        ))
                        fig_yk.add_trace(go.Bar(
                            name="Aksiyon Eşiği (En Güçlü %50)",
                            x=yk1["hammadde"],
                            y=yk1["aksiyon_top50_pct"],
                            marker_color="#e5c158",
                            text=[f"%{v:.1f}" for v in yk1["aksiyon_top50_pct"]],
                            textposition="outside",
                            textfont=dict(size=12, color="#f8fafc"),
                            hovertemplate="%{x} · Aksiyon %50: %{y:.1f}%<extra></extra>",
                        ))
                        fig_yk.add_trace(go.Bar(
                            name="Yüksek Güven (En Güçlü %30)",
                            x=yk1["hammadde"],
                            y=yk1["guclu_top30_pct"],
                            marker_color="#34d399",
                            text=[f"%{v:.1f}" for v in yk1["guclu_top30_pct"]],
                            textposition="outside",
                            textfont=dict(size=12, color="#34d399"),
                            hovertemplate="%{x} · Güçlü %30: %{y:.1f}%<extra></extra>",
                        ))
                        fig_yk.add_hline(
                            y=50.0,
                            line_color="rgba(248,113,113,0.70)",
                            line_width=1.4,
                            line_dash="dash",
                            annotation_text="Rastgele Tahmin (%50)",
                            annotation_font_color="#f87171",
                            annotation_font_size=11,
                        )
                        fig_yk = dark_plotly_duzeni(fig_yk, yukseklik=320, legend_goster=True)
                        fig_yk.update_layout(barmode="group", bargap=0.22, bargroupgap=0.08, hovermode="closest")
                        fig_yk.update_yaxes(range=[0, 96], ticksuffix="%")
                        plotly_goster(fig_yk)

                    with yg2:
                        satir_html = ""
                        for _, r in yk1.iterrows():
                            pv = float(r["genel_p"])
                            p_str = "< 0.001" if pv < 0.001 else f"{pv:.3f}"
                            satir_html += (
                                f"<tr><td><b>{escape(str(r['hammadde']))}</b></td>"
                                f"<td class='num'>%{float(r['genel_yon_pct']):.1f}</td>"
                                f"<td class='num pos'>%{float(r['aksiyon_top50_pct']):.1f}</td>"
                                f"<td class='num pos'>%{float(r['guclu_top30_pct']):.1f}</td>"
                                f"<td class='num'>{p_str}</td></tr>"
                            )
                        html_yaz(
                            '<table class="clean-table" style="margin-top:8px">'
                            '<thead><tr><th>Emtia</th><th class="num">Genel</th><th class="num">Aksiyon</th><th class="num">Güçlü</th><th class="num">p-değeri</th></tr></thead>'
                            f"<tbody>{satir_html}</tbody></table>"
                            '<p class="fx-note" style="margin-top:12px">'
                            'Tüm 3 emtiada p &lt; 0.05 olduğu için yön başarısı şansa bağlı değildir. '
                            'Test 2012–2026 arasında 172–175 aylık sızıntısız walk-forward gözlemi kapsar.</p>'
                        )

        if tah_ozet.empty:
            with st.container(border=True):
                bos_durum("Denetim tablosu yok", "data/hibrit_tahmin_sonuc.csv dosyasını oluşturan scripti çalıştırın.")
        else:
            kolonlar = list(tah_ozet.columns)
            model_kol = "model" if "model" in kolonlar else None
            oran_kol = "ar1_e_oran" if "ar1_e_oran" in kolonlar else None
            ham_kol = next((k for k in ["hammadde_id", "hammadde"] if k in kolonlar), None)
            ufuk_kol = next((k for k in ["ufuk_ay", "ufuk"] if k in kolonlar), None)
            p_kol = "DM_p" if "DM_p" in kolonlar else next((k for k in kolonlar if "dm" in k.lower() and "p" in k.lower().replace("dm", "")), None)

            if model_kol and oran_kol:
                d = tah_ozet.copy()
                d[oran_kol] = pd.to_numeric(d[oran_kol], errors="coerce")
                d = d.dropna(subset=[oran_kol])
                d = d[d[model_kol] != "ar1_working"]

                d_secili = d[d[ham_kol] == secili_hid] if ham_kol else d
                if d_secili.empty:
                    d_secili = d

                ozet = d_secili.groupby(model_kol)[oran_kol].mean().sort_values()
                gecen = int((ozet < 1.0).sum())

                sk1, sk2, sk3 = st.columns(3)
                with sk1:
                    kpi_karti(
                        f"{m_bilgi['hammadde']} için başarılı model",
                        f"{gecen} / {len(ozet)}",
                        "Hata < 1.0",
                        "Basit referans modelden daha isabetli",
                        "pos" if gecen > 0 else "neg",
                    )
                with sk2:
                    if len(ozet):
                        kpi_karti(
                            "En düşük hatalı model",
                            model_adi(str(ozet.index[0])),
                            f"{ozet.iloc[0]:.2f}x",
                            "Referansa göre ortalama hata oranı",
                            "pos" if ozet.iloc[0] < 1.0 else "neg",
                        )
                with sk3:
                    if p_kol:
                        pv = pd.to_numeric(d_secili[p_kol], errors="coerce")
                        anlamli = int(((pv < 0.05) & (d_secili[oran_kol] < 1.0)).sum())
                        kpi_karti(
                            "İstatistiksel olarak kanıtlı",
                            f"{anlamli} / {len(d_secili)}",
                            "p < 0.05",
                            "Şansa bağlı olmayan üstünlük (DM testi)",
                            "pos" if anlamli > 0 else "neu",
                        )
                    else:
                        kpi_karti("Test edilen senaryo", f"{len(d_secili)}", "Toplam", "Ufuk ve model kombinasyonları", "neu")

                sc1, sc2 = st.columns([1.7, 1])
                with sc1:
                    with st.container(border=True):
                        kart_basligi(
                            f"{m_bilgi['hammadde']} için modeller basit referansı geçiyor mu?",
                            "1.00 çizgisinin solundaki (yeşil) modeller referanstan daha az hata yapar (★ seçili model).",
                        )
                        fig_s = yatay_cubuk(
                            [model_adi(str(k)) for k in ozet.index], list(ozet.values), model_adi(secili_model),
                            yukseklik=max(220, 52 * len(ozet) + 40), para=False, referans=1.0, iyi_dusuk=True,
                        )
                        fig_s.update_xaxes(range=[0, max(1.2, float(ozet.max()) * 1.15)])
                        plotly_goster(fig_s)
                with sc2:
                    with st.container(border=True):
                        kart_basligi("Bu sayfa ne anlatıyor?")
                        html_yaz("""
                            <ul class="plain-list">
                                <li><b>1.00 çizgisi basit kontrol modelidir.</b> Bir yapay zekâ modelinin işe yaraması için bu çizginin solunda (1.00'in altında) kalması gerekir.</li>
                                <li><b>Yeşil çubuk daha az hata demektir.</b> Örneğin 0.85 değeri, modelin kontrol modeline göre %15 daha isabetli tahmin yaptığını gösterir.</li>
                                <li><b>Geleceği görme sızıntısı yoktur.</b> Tüm skorlar yalnızca geçmiş verilerle adım adım (walk-forward) üretilmiştir.</li>
                            </ul>
                        """)

                with st.expander("Sadeleştirilmiş denetim özetini göster"):
                    detay = d_secili.copy()
                    detay["Model"] = detay[model_kol].map(lambda x: model_adi(str(x)))
                    detay["Durum"] = np.where(detay[oran_kol] < 1.0, "Referansı Geçti", "Geride Kaldı")
                    goster_kols = ["Model"]
                    kol_cfg = {
                        "Model": st.column_config.TextColumn("Tahmin Modeli"),
                        oran_kol: st.column_config.NumberColumn("Referansa Göre Hata Oranı", format="%.3f"),
                        "Durum": st.column_config.TextColumn("Sonuç"),
                    }
                    if ufuk_kol:
                        goster_kols.append(ufuk_kol)
                        kol_cfg[ufuk_kol] = st.column_config.NumberColumn("Ufuk (Ay)", format="%d ay")
                    goster_kols.append(oran_kol)
                    if p_kol:
                        detay[p_kol] = pd.to_numeric(detay[p_kol], errors="coerce")
                        goster_kols.append(p_kol)
                        kol_cfg[p_kol] = st.column_config.NumberColumn("DM p-Değeri", format="%.4f")
                    goster_kols.append("Durum")
                    detay = detay[goster_kols].sort_values(oran_kol)
                    tablo_goster(detay, kol_cfg, yukseklik=360)
            else:
                with st.container(border=True):
                    bos_durum("Özet çıkarılamadı", "Tabloda model ve ar1_e_oran sütunları bulunamadı; ayrıntılar aşağıdaki tabloda.")
                with st.expander("Ham denetim tablosunu göster", expanded=True):
                    tablo_goster(tah_ozet, yukseklik=420)

    # =========================================================================
    # SAYFA 7: ABC ANALİZİ & RAPOR
    # =========================================================================
    elif sayfa == "ABC Analizi & Rapor":
        with st.container(border=True):
            kart_basligi("Yönetici raporunu dışa aktar", "Seçili hammadde, model, güncel stok ve FinBERT haberleriyle anlık rapor üretir.")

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
                    label="Excel raporunu indir (.xlsx)",
                    data=excel_bytes,
                    file_name=f"TOMODITY_Rapor_{secili_hid}_{tarih_etiket}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    **genis(),
                )
            with r_col2:
                st.download_button(
                    label="Yönetici özetini indir (.html)",
                    data=html_bytes,
                    file_name=f"TOMODITY_Yonetici_Ozeti_{secili_hid}_{tarih_etiket}.html",
                    mime="text/html",
                    **genis(),
                )

        c1, c2 = st.columns([1.4, 1])
        with c1:
            with st.container(border=True):
                kart_basligi("Fabrika envanter parametreleri", "EOQ, ROP ve güvenlik stoğu (SS)")
                tablo_goster(env_tablo.reset_index(drop=True), ENV_ETIKET)
        with c2:
            with st.container(border=True):
                kart_basligi("ABC harcama dağılımı", "Yıllık harcamanın hammaddelere göre payı")
                fig_pie = px.pie(
                    env_tablo.reset_index(), values="yillik_harcama_usd", names="hammadde",
                    hole=0.62, color="ABC",
                    color_discrete_map={"A": "#e5c158", "B": "#7c93b8", "C": "#475569"},
                )
                fig_pie.update_traces(
                    textinfo="percent", textfont=dict(size=12, color="#091224"),
                    marker=dict(line=dict(color="#0f1c34", width=3)), sort=False,
                )
                fig_pie = dark_plotly_duzeni(fig_pie, yukseklik=320, legend_goster=True)
                fig_pie.update_layout(hovermode="closest", legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5, font=dict(size=12, color="#b4c0d4")))
                plotly_goster(fig_pie)


if __name__ == "__main__":
    main()
