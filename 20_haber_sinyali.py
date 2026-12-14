r"""


Çalıştırmak için:
    & c:\python315\python.exe 20_haber_sinyali.py
"""

import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

DATA_DIR = Path("data")
FIYAT_CSV = DATA_DIR / "fiyatlar.csv"
HABER_ENDEKS_CSV = DATA_DIR / "haber_endeksleri.csv"
CANLI_HABER_CSV = DATA_DIR / "canli_haberler.csv"

# 1. FRED Üzerinden API Anahtarsız Çekilebilen Haber Tabanlı Endeksler (1990+)
FRED_SERILERI = {
    "epu_haber_endeksi": "USEPUINDXM",        # Economic Policy Uncertainty Index (Gazete Haber Arşivi Bazlı)
    "ticaret_haber_vol": "EMVTRADEPOLEMV",    # Trade Policy News Equity Market Volatility Tracker
    "makro_haber_vol": "EMVMACROBUS",         # Macro & Business News Volatility Tracker
    "enflasyon_haber_vol": "EMVMACROINFLATION" # Inflation & Commodity News Tracker
}

# 2. GDELT 2.0 API Sorguları (Arz Şoku Odaklı Küresel Haber Hacmi)
GDELT_SORGULARI = {
    "pamuk": '(cotton) AND (drought OR "export ban" OR harvest OR shortage OR USDA OR textile)',
    "aluminyum": '(aluminum OR aluminium) AND (smelter OR LME OR sanctions OR shortage OR energy OR tariff)',
    "bugday": '(wheat) AND (drought OR "export ban" OR Ukraine OR harvest OR USDA OR shortage)',
}

# 3. Canlı RSS Sorguları ve Emtia Arz-Talep Sözlüğü (Supply Shock vs. Demand Slump)
RSS_SORGULARI = {
    "pamuk": "cotton+price+harvest+textile+commodities",
    "aluminyum": "aluminum+price+LME+smelter+commodities",
    "bugday": "wheat+price+grain+harvest+USDA+commodities",
}

# Emtialarda arz kısıtı (kuraklık, savaş, yaptırım) fiyatları YÜKSELTİR (+1: Bullish / Fiyat Artış Baskısı)
ARZ_SOKU_POZITIF_KELIMELER = [
    "drought", "shortage", "deficit", "ban", "sanctions", "war", "strike", "curb",
    "cut", "tariff", "disruption", "rally", "surge", "jump", "soar", "high", "tight",
    "frost", "flood", "decline in output", "smelter closure", "low inventory"
]

# Bolluk, rekor hasat veya talep çöküşü (resesyon) fiyatları DÜŞÜRÜR (-1: Bearish / Fiyat Düşüş Baskısı)
BOLLUK_NEGATIF_KELIMELER = [
    "surplus", "bumper", "record harvest", "glut", "slump", "recession", "drop",
    "fall", "plunge", "weak demand", "slowdown", "ample", "oversupply", "low price"
]


def fred_haber_serilerini_cek(aylik_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """FRED üzerinden gazete tabanlı ekonomik/ticari belirsizlik serilerini indirir."""
    out = pd.DataFrame(index=aylik_idx)
    ym_hedef = aylik_idx.to_period("M")

    for ad, kod in FRED_SERILERI.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={kod}"
        try:
            df = pd.read_csv(url)
            tarih_kol = df.columns[0]
            deger_kol = df.columns[1]
            df[tarih_kol] = pd.to_datetime(df[tarih_kol], errors="coerce")
            df[deger_kol] = pd.to_numeric(df[deger_kol], errors="coerce")
            df = df.dropna(subset=[tarih_kol]).set_index(tarih_kol).sort_index()
            df["ym"] = df.index.to_period("M")
            aylik_seri = df.groupby("ym")[deger_kol].mean()
            out[ad] = aylik_seri.reindex(ym_hedef).values
            print(f"  [FRED OK] {ad:22s} ({kod}) indirildi -> Dolu ay: {out[ad].notna().sum()}")
        except Exception as e:
            print(f"  [FRED UYARI] {ad} indirilemedi: {e}")
            out[ad] = np.nan

    return out


def gdelt_tarihsel_hacim_cek(aylik_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """GDELT DOC 2.0 API üzerinden 2017+ aylık emtia arz şoku haber yoğunluğunu çeker."""
    out = pd.DataFrame(index=aylik_idx)
    ym_hedef = aylik_idx.to_period("M")

    for hid, sorgu in GDELT_SORGULARI.items():
        encoded_q = urllib.parse.quote(sorgu)
        url = (
            f"https://api.gdeltproject.org/api/v2/doc/doc?"
            f"query={encoded_q}&mode=timelinevolnorm&format=json&timespan=8y"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = json.loads(resp.read().decode("utf-8"))

            timeline = raw.get("timeline", [])
            if timeline and "data" in timeline[0]:
                kayitlar = timeline[0]["data"]
                gdf = pd.DataFrame(kayitlar)
                gdf["date"] = pd.to_datetime(gdf["date"], format="%Y%m%dT%H%M%SZ", errors="coerce")
                gdf["value"] = pd.to_numeric(gdf["value"], errors="coerce")
                gdf = gdf.dropna(subset=["date"]).set_index("date").sort_index()
                gdf["ym"] = gdf.index.to_period("M")
                aylik_hacim = gdf.groupby("ym")["value"].mean()
                out[f"{hid}_gdelt_hacim"] = aylik_hacim.reindex(ym_hedef).values
                print(f"  [GDELT OK] {hid:10s} arz şoku haber hacmi indirildi -> Dolu ay: {out[f'{hid}_gdelt_hacim'].notna().sum()}")
            else:
                out[f"{hid}_gdelt_hacim"] = np.nan
        except Exception as e:
            print(f"  [GDELT UYARI] {hid} verisi çekilemedi: {e}")
            out[f"{hid}_gdelt_hacim"] = np.nan
        time.sleep(0.8)

    return out


def baslik_arz_talep_puanla(baslik: str) -> tuple[float, str]:
    """
    Emtia piyasasına özgü sözlük tabanlı duygu/arz-şoku puanlaması:
    Arz daralması / kıtlık kelimeleri -> Pozitif Fiyat Baskısı (+1)
    Bolluk / resesyon kelimeleri -> Negatif Fiyat Baskısı (-1)
    """
    metin = baslik.lower()
    poz_sayac = sum(1 for k in ARZ_SOKU_POZITIF_KELIMELER if k in metin)
    neg_sayac = sum(1 for k in BOLLUK_NEGATIF_KELIMELER if k in metin)

    net = poz_sayac - neg_sayac
    if net > 0:
        return float(np.clip(net * 0.5, 0.25, 1.0)), "Yukarı Yönlü Baskı (Arz Riski / Artış)"
    elif net < 0:
        return float(np.clip(net * 0.5, -1.0, -0.25)), "Aşağı Yönlü Baskı (Bolluk / Düşüş)"
    return 0.0, "Nötr / Dengeli"


def canli_rss_haberleri_cek() -> pd.DataFrame:
    """Google News RSS üzerinden her hammadde için güncel haber başlıklarını çeker ve puanlar."""
    satirlar = []
    for hid, q in RSS_SORGULARI.items():
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            items = root.findall(".//item")[:15]
            for it in items:
                title = it.findtext("title", default="").strip()
                pub_date = it.findtext("pubDate", default="").strip()
                link = it.findtext("link", default="").strip()
                skor, etiket = baslik_arz_talep_puanla(title)
                satirlar.append(dict(
                    hammadde_id=hid,
                    tarih=pub_date,
                    baslik=title,
                    fiyat_baski_skoru=skor,
                    etki_etiketi=etiket,
                    link=link
                ))
            print(f"  [RSS OK] {hid:10s} için {len(items)} güncel haber başlığı puanlandı.")
        except Exception as e:
            print(f"  [RSS UYARI] {hid} canlı haberleri çekilemedi: {e}")

    return pd.DataFrame(satirlar)


def sızıntısız_haber_z_skorlari_uret(df_ham: pd.DataFrame) -> pd.DataFrame:
    """
    İndirilen ham haber endekslerinden yalnızca geçmişe bakan (rolling 36 ay)
    Z-skorları ve 3 aylık değişim ivmeleri üretir.
    """
    out = df_ham.copy()
    for col in ["epu_haber_endeksi", "ticaret_haber_vol", "makro_haber_vol", "enflasyon_haber_vol"]:
        if col in out.columns and out[col].notna().sum() > 36:
            x = np.log(out[col].clip(lower=1.0)).ffill()
            mu = x.rolling(36, min_periods=18).mean()
            sd = x.rolling(36, min_periods=18).std().replace(0, np.nan)
            out[f"{col}_z"] = ((x - mu) / sd).clip(-3.0, 3.0)
            out[f"{col}_d3"] = x.diff(3)

    for hid in ["pamuk", "aluminyum", "bugday"]:
        g_col = f"{hid}_gdelt_hacim"
        if g_col in out.columns and out[g_col].notna().sum() > 24:
            x = out[g_col].ffill()
            mu = x.rolling(24, min_periods=12).mean()
            sd = x.rolling(24, min_periods=12).std().replace(0, np.nan)
            out[f"{hid}_haber_hacim_z"] = ((x - mu) / sd).clip(-3.0, 3.0)

    return out


def main():
    DATA_DIR.mkdir(exist_ok=True)
    if FIYAT_CSV.exists():
        fiy_df = pd.read_csv(FIYAT_CSV, parse_dates=["tarih"])
        aylik_idx = pd.DatetimeIndex(sorted(fiy_df["tarih"].unique()))
    else:
        aylik_idx = pd.date_range("1990-01-01", "2025-12-01", freq="MS")

    print("1/3 - FRED Tarihsel Haber ve Belirsizlik Endeksleri İndiriliyor...")
    df_fred = fred_haber_serilerini_cek(aylik_idx)

    print("\n2/3 - GDELT 2.0 Küresel Emtia Arz Şoku Haber Hacimleri İndiriliyor...")
    df_gdelt = gdelt_tarihsel_hacim_cek(aylik_idx)

    birlesik = pd.concat([df_fred, df_gdelt], axis=1)
    birlesik.index.name = "tarih"
    birlesik_z = sızıntısız_haber_z_skorlari_uret(birlesik)
    birlesik_z.to_csv(HABER_ENDEKS_CSV)
    print(f"\n-> Tarihsel haber endeksleri kaydedildi: {HABER_ENDEKS_CSV} (Boyut: {birlesik_z.shape})")

    print("\n3/3 - Canlı RSS Emtia Haber Başlıkları ve Arz-Talep Duygu Skorları Çekiliyor...")
    df_canli = canli_rss_haberleri_cek()
    if not df_canli.empty:
        df_canli.to_csv(CANLI_HABER_CSV, index=False)
        ozet = df_canli.groupby("hammadde_id")["fiyat_baski_skoru"].agg(["count", "mean"]).round(3)
        print("\n=== GÜNCEL AY CANLI HABER BASKI ÖZETİ (+: Artış Baskısı, -: Düşüş Baskısı) ===")
        print(ozet.to_string())
        print(f"-> Canlı haberler kaydedildi: {CANLI_HABER_CSV}")


if __name__ == "__main__":
    main()