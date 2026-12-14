r"""
Adım 21 - Fiziki Arz, İklim (NOAA ONI), Çin Makro ve Ay-Sonu Mikroyapı Sinyalleri
---------------------------------------------------------------------------------
Üretilen Sızıntısız Sinyaller (data/gelismis_sinyaller.csv):
  1) NOAA ONI (El Nino / La Nina): 1950+ aylık okyanus sıcaklık anomalisi (Buğday & Pamuk)
  2) Çin Para/Kredi İvmesi (FRED M2) & ABD Sanayi Üretimi (INDPRO): Alüminyum talep öncüsü
  3) Ay Sonu Kapanış vs Aylık Ortalama Farkı (eom_vs_avg): Working etkisini kıran ay-içi ivme
  4) Haftalık Getiri Asimetrisi (Yukarı/Aşağı Oynaklık Oranı & Çarpıklık): Kuyruk riski öncüsü

Çalıştırmak için:
    & c:\python315\python.exe 21_gelismis_sinyaller.py
"""

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path("data")
FIYAT_CSV = DATA_DIR / "fiyatlar.csv"
CIKTI_CSV = DATA_DIR / "gelismis_sinyaller.csv"

# FRED üzerinden API anahtarsız çekilebilen küresel sanayi ve Çin likidite öncüleri
FRED_MAKRO = {
    "cin_m2": "MYAGM2CNM189N",      # Çin M2 Para Arzı (Metal talebinin en güçlü 3-6 aylık öncüsü)
    "abd_sanayi": "INDPRO",         # ABD Sanayi Üretim Endeksi
    "abd_10y_2y": "T10Y2Y",         # Verim Eğrisi Eğimi (Resesyon / Talep daralması öncüsü)
}

# Yahoo Finance vadeli kontrat kodları (Ay-sonu kapanış ve ay-içi asimetri için)
YF_KONTRATLAR = {
    "pamuk": "CT=F",
    "bugday": "ZW=F",
    "aluminyum": "HG=F",  # Bakır vadeli kontratı (LME Alüminyumun en likit günlük vekili)
}


def noaa_oni_iklim_cek(aylik_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """NOAA CPC resmi El Nino / La Nina (ONI) endeksini indirir."""
    out = pd.DataFrame(index=aylik_idx)
    url = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
    sezon_ay = {
        "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
        "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12
    }
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            metin = resp.read().decode("utf-8", errors="ignore")

        satirlar = []
        for line in metin.splitlines()[1:]:
            parcalar = line.split()
            if len(parcalar) >= 4 and parcalar[0] in sezon_ay:
                ay = sezon_ay[parcalar[0]]
                yil = int(parcalar[1])
                anom = float(parcalar[3])
                satirlar.append((pd.Timestamp(year=yil, month=ay, day=1), anom))

        df_oni = pd.DataFrame(satirlar, columns=["tarih", "oni_anomali"]).set_index("tarih").sort_index()
        # ONI 3 aylık ortalama olduğu ve 1 ay gecikmeli yayınlandığı için 1 ay shift uygulanır (sızıntısız)
        oni_s = df_oni["oni_anomali"].shift(1).reindex(aylik_idx).ffill()
        out["oni_iklim"] = oni_s
        out["oni_abs_stres"] = oni_s.abs()                 # Hem şiddetli El Nino hem La Nina kuraklık/sel riskidir
        out["oni_ivme3"] = oni_s.diff(3)                   # İklim rejimine geçiş hızı
        print(f"  [NOAA OK] El Nino / La Nina (ONI) indirildi -> Dolu ay: {out['oni_iklim'].notna().sum()}")
    except Exception as e:
        print(f"  [NOAA UYARI] ONI indirilemedi: {e}")
    return out


def fred_sanayi_kredi_cek(aylik_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """FRED üzerinden Çin likidite ivmesi, sanayi üretimi ve verim eğrisini çeker."""
    out = pd.DataFrame(index=aylik_idx)
    ym_hedef = aylik_idx.to_period("M")

    for ad, kod in FRED_MAKRO.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={kod}"
        try:
            df = pd.read_csv(url)
            t_col, v_col = df.columns[0], df.columns[1]
            df[t_col] = pd.to_datetime(df[t_col], errors="coerce")
            df[v_col] = pd.to_numeric(df[v_col], errors="coerce")
            df = df.dropna(subset=[t_col]).set_index(t_col).sort_index()
            df["ym"] = df.index.to_period("M")
            aylik = df.groupby("ym")[v_col].last().reindex(ym_hedef)
            seri = pd.Series(aylik.values, index=aylik_idx).ffill()

            if ad in ("cin_m2", "abd_sanayi"):
                # Yayın gecikmesi için 1 ay shift + yıllık büyüme ivmesi
                yoy = np.log(seri.clip(lower=1.0)).diff(12).shift(1)
                out[f"{ad}_yoy"] = yoy
                out[f"{ad}_ivme3"] = yoy.diff(3)
            else:
                out[ad] = seri
            print(f"  [FRED OK] {ad:14s} ({kod}) indirildi -> Dolu ay: {seri.notna().sum()}")
        except Exception as e:
            print(f"  [FRED UYARI] {ad} indirilemedi: {e}")
    return out


def mikroyapi_ve_eom_sinyalleri_cek(aylik_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Günlük vadeli kontrat verilerinden:
      - eom_vs_avg: Ay sonu kapanış / Aylık ortalama farkı (Working etkisini kırar)
      - yukari_vol_orani: Ay içi pozitif günlerin oynaklığı / toplam oynaklık (Kuyruk riski)
    """
    out = pd.DataFrame(index=aylik_idx)
    ym_hedef = aylik_idx.to_period("M")

    for hid, ticker in YF_KONTRATLAR.items():
        try:
            df_g = yf.download(ticker, start="2000-01-01", progress=False, auto_adjust=True)
            if df_g.empty:
                continue
            close = df_g["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = close.dropna()
            close.index = pd.to_datetime(close.index).tz_localize(None)

            r_gun = np.log(close).diff()
            df_m = pd.DataFrame({"close": close, "r": r_gun})
            df_m["ym"] = df_m.index.to_period("M")

            # 1) Ay sonu kapanışın aylık ortalamaya log-farkı (Ay içinde fiyat yukarı mı kapandı?)
            ay_ort = df_m.groupby("ym")["close"].mean()
            ay_son = df_m.groupby("ym")["close"].last()
            eom_vs_avg = np.log(ay_son / ay_ort)

            # 2) Ay içi yukarı/aşağı oynaklık asimetrisi
            def asimetri(x):
                if len(x) < 10:
                    return np.nan
                pos_v = np.sqrt(np.mean(np.maximum(x, 0) ** 2))
                neg_v = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
                return (pos_v - neg_v) / (pos_v + neg_v + 1e-6)

            vol_asim = df_m.groupby("ym")["r"].apply(asimetri)
            ay_vol = df_m.groupby("ym")["r"].std() * np.sqrt(21)

            out[f"{hid}_eom_vs_avg"] = eom_vs_avg.reindex(ym_hedef).values
            out[f"{hid}_vol_asimetri"] = vol_asim.reindex(ym_hedef).values
            out[f"{hid}_ayici_vol"] = ay_vol.reindex(ym_hedef).values
            print(f"  [YF OK]   {hid:10s} ({ticker}) ay-sonu & asimetri hesaplandı -> Dolu ay: {out[f'{hid}_eom_vs_avg'].notna().sum()}")
        except Exception as e:
            print(f"  [YF UYARI] {hid} ({ticker}) çekilemedi: {e}")

    return out


def main():
    DATA_DIR.mkdir(exist_ok=True)
    if FIYAT_CSV.exists():
        fiy_df = pd.read_csv(FIYAT_CSV, parse_dates=["tarih"])
        aylik_idx = pd.DatetimeIndex(sorted(fiy_df["tarih"].unique()))
    else:
        aylik_idx = pd.date_range("1990-01-01", "2026-12-01", freq="MS")

    print("1/3 - NOAA El Nino / La Nina (ONI) İklim Endeksi İndiriliyor...")
    df_oni = noaa_oni_iklim_cek(aylik_idx)

    print("\n2/3 - FRED Çin Kredi İvmesi, Sanayi Üretimi ve Verim Eğrisi İndiriliyor...")
    df_fred = fred_sanayi_kredi_cek(aylik_idx)

    print("\n3/3 - Vadeli Kontrat Ay-Sonu (EOM) ve Asimetrik Oynaklık Sinyalleri Hesaplanıyor...")
    df_yf = mikroyapi_ve_eom_sinyalleri_cek(aylik_idx)

    birlesik = pd.concat([df_oni, df_fred, df_yf], axis=1)
    birlesik.index.name = "tarih"
    birlesik.to_csv(CIKTI_CSV)
    print(f"\n[TAMAMLANDI] Yeni sinyaller kaydedildi: {CIKTI_CSV} | Boyut: {birlesik.shape}")


if __name__ == "__main__":
    main()