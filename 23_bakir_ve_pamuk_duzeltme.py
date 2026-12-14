r"""
Adım 23 - Buğday -> Bakır Geçişi ve Pamuk (CT=F) Ay-Sonu Sinyal Düzeltmesi
--------------------------------------------------------------------------
Çalıştırmak için:
    & c:\python315\python.exe 23_bakir_ve_pamuk_yukseltme.py
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

DB = Path("data/envanter.db")
DIS_CSV = Path("data/dis_degiskenler.csv")
GELISMIS_CSV = Path("data/gelismis_sinyaller.csv")


def bakir_veritabanina_ekle():
    dis = pd.read_csv(DIS_CSV, parse_dates=["tarih"]).set_index("tarih").sort_index()
    if "bakir" not in dis.columns:
        raise KeyError("data/dis_degiskenler.csv içinde 'bakir' sütunu bulunamadı.")

    with sqlite3.connect(DB) as con:
        fiy_mevcut = pd.read_sql("SELECT DISTINCT tarih FROM fiyat ORDER BY tarih", con, parse_dates=["tarih"])
        tuk_mevcut = pd.read_sql("SELECT DISTINCT tarih FROM tuketim ORDER BY tarih", con, parse_dates=["tarih"])

        # Eski buğday kayıtlarını temizle (temiz 3'lü sepet: aluminyum, bakir, pamuk)
        for tablo in ["hammadde", "fiyat", "tuketim", "tahmin", "sim_stok", "sim_siparis"]:
            kol = "id" if tablo == "hammadde" else "hammadde_id"
            con.execute(f"DELETE FROM {tablo} WHERE {kol} IN ('bugday', 'bakir')")

        # 1) Hammadde parametreleri (Sanayi ölçeğinde Bakır: ~35 ton/ay, L=1 ay, S=$450, h=%18)
        con.execute(
            """INSERT INTO hammadde (id, ad, tedarik_suresi_ay, siparis_maliyeti, tutma_orani)
               VALUES ('bakir', 'Bakır', 1, 450.0, 0.18)"""
        )

        # 2) Fiyat serisi
        bakir_fiy = dis["bakir"].reindex(fiy_mevcut["tarih"]).ffill().bfill()
        df_f = pd.DataFrame({
            "tarih": fiy_mevcut["tarih"].dt.strftime("%Y-%m-%d"),
            "hammadde_id": "bakir",
            "fiyat_usd_ton": bakir_fiy.values,
        })
        df_f.to_sql("fiyat", con, if_exists="append", index=False)

        # 3) Tüketim serisi (Sabit tohumlu, gerçekçi sanayi mevsimselliği)
        rng = np.random.default_rng(42)
        aylar = tuk_mevcut["tarih"].dt.month.values
        mevsim = 1.0 + 0.08 * np.sin(2 * np.pi * (aylar - 3) / 12.0)
        miktar = np.maximum(15.0, 35.0 * mevsim * rng.normal(1.0, 0.08, size=len(aylar)))
        df_t = pd.DataFrame({
            "tarih": tuk_mevcut["tarih"].dt.strftime("%Y-%m-%d"),
            "hammadde_id": "bakir",
            "miktar_ton": np.round(miktar, 2),
        })
        df_t.to_sql("tuketim", con, if_exists="append", index=False)

    print("[OK] 'bakir' veritabanına (hammadde, fiyat, tuketim) eklendi ve 'bugday' kaldırıldı.")


def yf_eom_hesapla(ticker: str, aylik_idx: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series, pd.Series]:
    ym_hedef = aylik_idx.to_period("M")
    df_g = yf.Ticker(ticker).history(start="2000-01-01", auto_adjust=True)
    if df_g.empty:
        return (
            pd.Series(np.nan, index=aylik_idx),
            pd.Series(np.nan, index=aylik_idx),
            pd.Series(np.nan, index=aylik_idx),
        )
    close = df_g["Close"].dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    r_gun = np.log(close).diff()
    df_m = pd.DataFrame({"close": close, "r": r_gun})
    df_m["ym"] = df_m.index.to_period("M")

    eom_vs_avg = np.log(df_m.groupby("ym")["close"].last() / df_m.groupby("ym")["close"].mean())

    def asimetri(x):
        if len(x) < 10:
            return np.nan
        pos_v = np.sqrt(np.mean(np.maximum(x, 0) ** 2))
        neg_v = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
        return (pos_v - neg_v) / (pos_v + neg_v + 1e-6)

    vol_asim = df_m.groupby("ym")["r"].apply(asimetri)
    ay_vol = df_m.groupby("ym")["r"].std() * np.sqrt(21)

    return (
        pd.Series(eom_vs_avg.reindex(ym_hedef).values, index=aylik_idx),
        pd.Series(vol_asim.reindex(ym_hedef).values, index=aylik_idx),
        pd.Series(ay_vol.reindex(ym_hedef).values, index=aylik_idx),
    )


def gelismis_sinyalleri_guncelle():
    gel = pd.read_csv(GELISMIS_CSV, parse_dates=["tarih"]).set_index("tarih").sort_index()
    idx = gel.index

    # Bakır için HG=F (zaten aluminyum sütunlarında çekilmişti, doğrudan kopyala)
    for ek in ["eom_vs_avg", "vol_asimetri", "ayici_vol"]:
        if f"aluminyum_{ek}" in gel.columns:
            gel[f"bakir_{ek}"] = gel[f"aluminyum_{ek}"]

    # Pamuk için CT=F'i Ticker.history ile tekrar çek
    eom_p, asim_p, vol_p = yf_eom_hesapla("CT=F", idx)
    gel["pamuk_eom_vs_avg"] = eom_p
    gel["pamuk_vol_asimetri"] = asim_p
    gel["pamuk_ayici_vol"] = vol_p

    gel.index.name = "tarih"
    gel.to_csv(GELISMIS_CSV)
    print(f"[OK] {GELISMIS_CSV} güncellendi -> pamuk_eom dolu ay: {gel['pamuk_eom_vs_avg'].notna().sum()}, bakir_eom dolu ay: {gel['bakir_eom_vs_avg'].notna().sum()}")


if __name__ == "__main__":
    bakir_veritabanina_ekle()
    gelismis_sinyalleri_guncelle()