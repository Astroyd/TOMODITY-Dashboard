r"""
Adım 25 - Emtia Bazlı Sızıntısız Otomatik Model Yönlendirici (Auto-Pilot Meta-Router)
-------------------------------------------------------------------------------------
Her emtia (aluminyum, bakir, pamuk) ve her ufuk (1, 3, 6 ay) için:
  - Yalnızca olgunlaşmış geçmiş (t - h ve öncesi, son 36 ay) hatalarına bakar.
  - Aday havuzundaki modellerin RMSE + Yön Doğruluğu skorunu hesaplar.
  - En iyi 2 uzman modeli (Top-2 Softmax) seçerek 'auto_pilot' tahminini üretir.
  - Sonuçları data/envanter.db (tahmin) ve data/hibrit_tahmin_sonuc.csv'ye yazar.

Çalıştırmak için:
    & c:\python315\python.exe 25_auto_pilot_router.py
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DB = Path("data/envanter.db")
CIKTI_CSV = Path("data/hibrit_tahmin_sonuc.csv")

ADAY_HAVUZ = [
    "pls_makro",
    "quant_yon_hibrit",
    "hibrit_ensemble",
    "haber_hibrit",
    "ridge_dis",
]
PENCERE_AY = 36
SOK_BAS, SOK_BIT = "2021-06-01", "2023-06-01"


def dm_p_bartlett(d: np.ndarray, h: int) -> float:
    n = len(d)
    if n < max(10, h + 2):
        return np.nan
    m = d.mean()
    g0 = np.mean((d - m) ** 2)
    g_sum = sum(2.0 * (1.0 - k / h) * np.mean((d - m)[k:] * (d - m)[: n - k]) for k in range(1, h))
    var = (g0 + g_sum) / n
    if var <= 0:
        return np.nan
    dm_stat = m / np.sqrt(var)
    hln_factor = np.sqrt(max(0.1, (n + 1 - 2 * h + h * (h - 1) / n) / n))
    return float(2 * (1 - stats.t.cdf(abs(dm_stat * hln_factor), df=n - 1)))


def holm_bonferroni_duzelt(p_serisi: pd.Series) -> pd.Series:
    p_vals = p_serisi.fillna(1.0).values
    m_toplam = len(p_vals)
    sirali_idx = np.argsort(p_vals)
    duzeltilmis = np.empty(m_toplam, dtype=float)
    onceki_max = 0.0
    for sira, idx in enumerate(sirali_idx):
        p_adj = min(1.0, p_vals[idx] * (m_toplam - sira))
        p_adj = max(onceki_max, p_adj)
        duzeltilmis[idx] = round(p_adj, 3)
        onceki_max = p_adj
    return pd.Series(duzeltilmis, index=p_serisi.index)


def auto_pilot_uret(tum_tahmin: pd.DataFrame) -> pd.DataFrame:
    kayitlar = []

    for (hid, h), g in tum_tahmin.groupby(["hammadde_id", "ufuk"]):
        mevcut_adaylar = [m for m in ADAY_HAVUZ if m in g["model"].unique()]
        if len(mevcut_adaylar) < 2:
            continue

        # Tarih bazlı tahmin matrisi ve referans bilgileri
        w_pred = g[g["model"].isin(mevcut_adaylar)].pivot(
            index="tarih", columns="model", values="tahmin_log_degisim"
        ).sort_index()

        meta = g.drop_duplicates("tarih").set_index("tarih")[
            ["hedef_tarih", "gercek_fiyat", "gercek_log_degisim"]
        ].reindex(w_pred.index)

        # Spot fiyat (p0) = gercek_fiyat / exp(gercek_log_degisim)
        p0_ser = meta["gercek_fiyat"] / np.exp(meta["gercek_log_degisim"])
        gercek_deg = meta["gercek_log_degisim"]

        tarihler = w_pred.index.tolist()
        secim_sayaci = {m: 0 for m in mevcut_adaylar}

        for i, t in enumerate(tarihler):
            row_preds = w_pred.iloc[i].dropna()
            if row_preds.empty:
                continue

            # Sızıntısız olgunlaşmış geçmiş: yalnızca [0 : i - h] aralığı
            olgun_bitis = i - h
            if olgun_bitis >= 12:
                bas = max(0, olgun_bitis - PENCERE_AY)
                gecmis_p = w_pred.iloc[bas:olgun_bitis]
                gecmis_y = gercek_deg.iloc[bas:olgun_bitis]

                skorlar = {}
                for m in row_preds.index:
                    valid = gecmis_p[m].notna() & gecmis_y.notna()
                    if valid.sum() < 10:
                        continue
                    pm = gecmis_p.loc[valid, m]
                    ym = gecmis_y.loc[valid]
                    rmse = float(np.sqrt(np.mean((pm - ym) ** 2))) + 1e-6
                    yon = float((np.sign(pm) == np.sign(ym)).mean())
                    # Düşük RMSE ve yüksek yön doğruluğunu ödüllendiren bileşik skor
                    skorlar[m] = (1.0 / rmse) * (0.5 + yon)

                if len(skorlar) >= 2:
                    # En iyi 2 uzman modeli seç (Top-2 Router)
                    top2 = sorted(skorlar.items(), key=lambda kv: kv[1], reverse=True)[:2]
                    secim_sayaci[top2[0][0]] += 1
                    s_vals = np.array([kv[1] for kv in top2])
                    w_top2 = s_vals / s_vals.sum()
                    dlog_ap = float(sum(w_top2[k] * row_preds[top2[k][0]] for k in range(2)))
                elif len(skorlar) == 1:
                    m_tek = next(iter(skorlar.keys()))
                    secim_sayaci[m_tek] += 1
                    dlog_ap = float(row_preds[m_tek])
                else:
                    dlog_ap = float(row_preds.mean())
            else:
                # İlk 12 olgunlaşmış ay dolana kadar eşit ağırlıklı güvenli başlangıç
                dlog_ap = float(row_preds.mean())

            p0 = float(p0_ser.iloc[i])
            kayitlar.append(dict(
                tarih=t.strftime("%Y-%m-%d"),
                hedef_tarih=str(meta["hedef_tarih"].iloc[i])[:10],
                hammadde_id=hid,
                ufuk=int(h),
                model="auto_pilot",
                tahmin_log_degisim=dlog_ap,
                tahmin_fiyat=p0 * np.exp(dlog_ap),
                gercek_fiyat=float(meta["gercek_fiyat"].iloc[i]),
                gercek_log_degisim=float(gercek_deg.iloc[i]),
            ))

        baskin = max(secim_sayaci.items(), key=lambda kv: kv[1])
        print(f"  [AUTO-PILOT] {hid:10s} | Ufuk: {h} ay | Baskın uzman: {baskin[0]} ({baskin[1]} ay)")

    return pd.DataFrame(kayitlar)


def performans_ozeti(con) -> pd.DataFrame:
    tum = pd.read_sql("SELECT * FROM tahmin", con, parse_dates=["tarih"])
    aday_modeller = [
        "ar1_working", "ridge_dis", "hibrit_ensemble",
        "quant_yon_hibrit", "haber_hibrit",
        "pls_makro", "kantil_asimetrik", "super_hibrit", "auto_pilot"
    ]
    satirlar = []

    for (hid, h), g in tum.groupby(["hammadde_id", "ufuk"]):
        w = g.pivot(index="tarih", columns="model", values="tahmin_log_degisim")
        if "naif" not in w.columns:
            continue
        mevcut_m = [m for m in aday_modeller if m in w.columns]
        gercek = g.drop_duplicates("tarih").set_index("tarih")["gercek_log_degisim"].reindex(w.index)

        sok_mask = (w.index >= SOK_BAS) & (w.index <= SOK_BIT)
        e_naif = (w["naif"] - gercek) ** 2
        e_ar1 = (w["ar1_working"] - gercek) ** 2 if "ar1_working" in w.columns else e_naif

        for m in mevcut_m:
            valid = w[m].notna() & w["naif"].notna() & gercek.notna()
            if valid.sum() < 12:
                continue
            em = (w.loc[valid, m] - gercek.loc[valid]) ** 2
            en = e_naif.loc[valid]
            ea = e_ar1.loc[valid]
            sok_v = sok_mask & valid

            satirlar.append(dict(
                hammadde=hid,
                ufuk_ay=h,
                model=m,
                n=int(valid.sum()),
                RMSE=round(float(np.sqrt(em.mean())), 4),
                naife_oran=round(float(np.sqrt(em.mean() / en.mean())), 3),
                ar1_e_oran=round(float(np.sqrt(em.mean() / ea.mean())), 3),
                sok_naife_oran=round(float(np.sqrt(em.loc[sok_v].mean() / en.loc[sok_v].mean())), 3) if sok_v.sum() else np.nan,
                DM_p=round(dm_p_bartlett((en - em).values, h), 3),
                yon_dogrulugu=round(float((np.sign(w.loc[valid, m]) == np.sign(gercek.loc[valid])).mean()), 3),
            ))

    df_ozet = pd.DataFrame(satirlar)
    df_ozet["DM_p_holm_tum"] = holm_bonferroni_duzelt(df_ozet["DM_p"])
    return df_ozet.sort_values(["ufuk_ay", "hammadde", "naife_oran"], ascending=[True, True, True])


def main():
    with sqlite3.connect(DB) as con:
        tum = pd.read_sql("SELECT * FROM tahmin", con, parse_dates=["tarih"])
        print("Auto-Pilot Meta-Router (Top-2 Sızıntısız Yönlendirici) Hesaplanıyor...")
        df_ap = auto_pilot_uret(tum)

        con.execute("DELETE FROM tahmin WHERE model = 'auto_pilot'")
        df_ap.to_sql("tahmin", con, if_exists="append", index=False)

        ozet = performans_ozeti(con)

    ozet.to_csv(CIKTI_CSV, index=False)
    print(f"\n[OK] 'auto_pilot' veritabanına yazıldı ve {CIKTI_CSV} güncellendi ({len(ozet)} satır).")
    print("\n=== AUTO-PILOT ÖZETİ ===")
    print(ozet[ozet["model"] == "auto_pilot"][
        ["hammadde", "ufuk_ay", "RMSE", "naife_oran", "ar1_e_oran", "DM_p", "yon_dogrulugu"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()