r"""
Adım 26 - FinBERT (ProsusAI/finbert) Tabanlı Canlı Emtia Haber & Duygu Analizi
------------------------------------------------------------------------------
Google News RSS üzerinden Alüminyum, Bakır ve Pamuk haberlerini çeker,
ProsusAI/finbert ile bağlamsal duygu analizi yapar ve data/canli_haberler.csv'ye yazar.

Çalıştırmak için:
    & c:\python315\python.exe 26_finbert_haber_analizi.py
"""

import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

CANLI_HABER_CSV = Path("data/canli_haberler.csv")

RSS_SORGULARI = {
    "pamuk": "cotton+price+harvest+textile+commodities",
    "aluminyum": "aluminum+price+LME+smelter+commodities",
    "bakir": "copper+price+LME+mining+commodities",
}

# Arz şoku içeren başlıklar (FinBERT bunları 'negative' görse de fiyatı YUKARI iter)
ARZ_SOKU_TERIMLERI = [
    "shortage", "deficit", "strike", "drought", "ban", "sanctions",
    "disruption", "curb", "tariff", "smelter closure", "tight supply", "low inventory"
]


def finbert_yukle():
    from transformers import pipeline
    print("[INFO] ProsusAI/finbert modeli yükleniyor...")
    return pipeline("sentiment-analysis", model="ProsusAI/finbert", truncation=True, max_length=128)


def haberleri_cek_ve_skorla():
    nlp = finbert_yukle()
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
            sonuclar = nlp(basliklar) if basliklar else []

            for it, res in zip(items, sonuclar):
                title = it.findtext("title", default="").strip()
                pub_date = it.findtext("pubDate", default="").strip()
                link = it.findtext("link", default="").strip()

                etiket_fb = res["label"].lower()   # positive / negative / neutral
                guven = float(res["score"])
                metin_kucuk = title.lower()
                arz_soku_var = any(k in metin_kucuk for k in ARZ_SOKU_TERIMLERI)

                # Emtia fiyat baskı skoruna dönüştürme [-1, +1]
                if arz_soku_var:
                    # Arz kısıtı/grev/kuraklık -> Fiyatı yukarı iter (+)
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
            print(f"  [OK] {hid:10s} -> {len(items)} haber FinBERT ile skorlandı.")
        except Exception as e:
            print(f"  [HATA] {hid}: {e}")

    df = pd.DataFrame(satirlar)
    if not df.empty:
        CANLI_HABER_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CANLI_HABER_CSV, index=False)
        print(f"\n[OK] Toplam {len(df)} haber {CANLI_HABER_CSV} dosyasına kaydedildi.")
        print("\n=== HAMMADDE BAZLI ORTALAMA FİYAT BASKI SKORU ===")
        print(df.groupby("hammadde_id")[["fiyat_baski_skoru", "finbert_guven"]].mean().round(3).to_string())


if __name__ == "__main__":
    haberleri_cek_ve_skorla()