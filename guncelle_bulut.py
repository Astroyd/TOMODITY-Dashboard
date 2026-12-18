"""
TOMODITY — Bulut Otomatik Veri, Canlı Vadeli & FinBERT Haber Güncelleyici
GitHub Actions tarafından günlük olarak çalıştırılır (Doğal Kauçuk, Alüminyum, Bakır).
"""

import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

CANLI_HABER_CSV = Path("data/canli_haberler.csv")
HABER_ENDEKS_CSV = Path("data/haber_endeksleri.csv")

RSS_SORGULARI = {
    "kaucuk": "natural+rubber+price+SICOM+tire+commodities",
    "aluminyum": "aluminum+price+LME+smelter+commodities",
    "bakir": "copper+price+LME+mining+commodities",
}

ARZ_SOKU_TERIMLERI = [
    "shortage", "deficit", "strike", "drought", "ban", "sanctions",
    "disruption", "curb", "tariff", "smelter closure", "tight supply",
    "low inventory", "cut", "war", "flood", "frost",
    "monsoon", "tapping", "leaf disease", "rain"
]
BOLLUK_TERIMLERI = [
    "surplus", "bumper", "record harvest", "glut", "slump", "recession",
    "drop", "fall", "plunge", "weak demand", "slowdown", "oversupply"
]


def finbert_yukle():
    try:
        from transformers import pipeline
        print("[INFO] ProsusAI/finbert yükleniyor...")
        return pipeline("sentiment-analysis", model="ProsusAI/finbert", truncation=True, max_length=128)
    except Exception as e:
        print(f"[UYARI] FinBERT yüklenemedi, sözlük yedeğine geçiliyor: {e}")
        return None


def haberleri_guncelle():
    nlp = finbert_yukle()
    satirlar = []

    for hid, q in RSS_SORGULARI.items():
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            items = root.findall(".//item")[:15]

            basliklar = [it.findtext("title", default="").strip() for it in items]
            sonuclar = nlp(basliklar) if (nlp is not None and basliklar) else [None] * len(items)

            for it, res in zip(items, sonuclar):
                title = it.findtext("title", default="").strip()
                pub_date = it.findtext("pubDate", default="").strip()
                link = it.findtext("link", default="").strip()
                metin = title.lower()
                arz_soku = any(k in metin for k in ARZ_SOKU_TERIMLERI)

                if res is not None:
                    etiket_fb = res["label"].lower()
                    guven = float(res["score"])
                    if arz_soku:
                        skor = round(min(1.0, 0.45 + 0.55 * guven), 3)
                        etiket = "Arz Riski (+)"
                    elif etiket_fb == "positive":
                        skor = round(guven * 0.85, 3)
                        etiket = "Yükseliş Eğilimi (+)"
                    elif etiket_fb == "negative":
                        skor = round(-guven * 0.85, 3)
                        etiket = "Düşüş / Zayıf Talep (-)"
                    else:
                        skor = 0.0
                        etiket = "Dengeli"
                else:
                    etiket_fb, guven = "sozluk", 0.0
                    poz = sum(1 for k in ARZ_SOKU_TERIMLERI if k in metin)
                    neg = sum(1 for k in BOLLUK_TERIMLERI if k in metin)
                    net = poz - neg
                    skor = float(np.clip(net * 0.5, -1.0, 1.0)) if net != 0 else 0.0
                    etiket = "Arz Riski (+)" if net > 0 else ("Bolluk (-)" if net < 0 else "Dengeli")

                satirlar.append(dict(
                    hammadde_id=hid,
                    tarih=pub_date,
                    baslik=title,
                    finbert_duygu=etiket_fb,
                    finbert_guven=round(guven, 3),
                    fiyat_baski_skoru=skor,
                    etki_etiketi=etiket,
                    link=link,
                ))
            print(f"[OK] {hid}: {len(items)} haber güncellendi.")
        except Exception as e:
            print(f"[HATA] {hid} RSS çekilemedi: {e}")

    df = pd.DataFrame(satirlar)
    if not df.empty:
        CANLI_HABER_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CANLI_HABER_CSV, index=False)
        print(f"[OK] Toplam {len(df)} haber kaydedildi.")


def fred_haber_endeks_guncelle():
    try:
        epu = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=USEPUINDXM")
        emv = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=EMVTRADEPOLEMV")

        epu.columns = ["tarih", "epu"]
        emv.columns = ["tarih", "emv"]
        epu["tarih"] = pd.to_datetime(epu["tarih"])
        emv["tarih"] = pd.to_datetime(emv["tarih"])
        epu["epu"] = pd.to_numeric(epu["epu"], errors="coerce")
        emv["emv"] = pd.to_numeric(emv["emv"], errors="coerce")

        df = pd.merge(epu, emv, on="tarih", how="outer").sort_values("tarih").set_index("tarih")
        df["epu_haber_endeksi_z"] = ((df["epu"] - df["epu"].rolling(60, min_periods=24).mean()) / df["epu"].rolling(60, min_periods=24).std()).clip(-3.5, 3.5)
        df["ticaret_haber_vol_z"] = ((df["emv"] - df["emv"].rolling(60, min_periods=24).mean()) / df["emv"].rolling(60, min_periods=24).std()).clip(-3.5, 3.5)

        if len(df.dropna(subset=["epu_haber_endeksi_z"])) > 50:
            df[["epu_haber_endeksi_z", "ticaret_haber_vol_z"]].to_csv(HABER_ENDEKS_CSV)
            print("[OK] FRED haber endeksleri güncellendi.")
    except Exception as e:
        print(f"[UYARI] FRED güncellemesi atlandı (mevcut dosya korundu): {e}")


def canli_vadeli_guncelle():
    try:
        import canli_vadeli
        canli_vadeli.guncelle(sessiz=False)
    except Exception as e:
        print(f"[UYARI] Canlı vadeli piyasa güncellemesi atlandı (mevcut dosyalar korundu): {e}")


def canli_chronos_guncelle():
    try:
        import canli_chronos
        canli_chronos.guncelle(sessiz=False)
    except Exception as e:
        print(f"[UYARI] Chronos olasılıksal tahmin güncellemesi atlandı (mevcut dosya korundu): {e}")


if __name__ == "__main__":
    haberleri_guncelle()
    fred_haber_endeks_guncelle()
    canli_vadeli_guncelle()
    canli_chronos_guncelle()
