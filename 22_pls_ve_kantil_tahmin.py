r"""
Adım 22 - PLS Faktör Sıkıştırma, Kantil Regresyon ve Olasılık Tabanlı Walk-Forward Motoru
------------------------------------------------------------------------------------------
Yeni Modeller:
  1) pls_makro        : Tüm makro, ikame, haber ve gelişmiş (Çin M2, EOM, asimetri)
                        sinyalleri 2 gizli PLS faktörüne sıkıştırır (gürültü filtresi).
  2) kantil_asimetrik : %50 (Medyan) + %75 (Üst Kuyruk) QuantileRegressor ve L2 Lojistik
                        yön olasılığıyla yukarı yönlü şokları yakalar.
  3) super_hibrit     : Eğitim-içi Ters-MSE ağırlıklarıyla sayısal + haber + PLS harmanı.

Çalıştırmak için:
    & c:\python315\python.exe 22_pls_ve_kantil_tahmin.py
"""

import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, QuantileRegressor, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

DB = Path("data/envanter.db")
DIS_CSV = Path("data/dis_degiskenler.csv")
HABER_CSV = Path("data/haber_endeksleri.csv")
GELISMIS_CSV = Path("data/gelismis_sinyaller.csv")
CIKTI_CSV = Path("data/hibrit_tahmin_sonuc.csv")

TEST_BASLANGIC = "2012-01-01"
HORIZONLAR = [1, 3, 6]
SOK_BAS, SOK_BIT = "2021-06-01", "2023-06-01"

MALIYET_SEPETI = {
    "pamuk": {"petrol_brent": 0.35, "soya": 0.25, "misir": 0.20, "ure": 0.20},
    "aluminyum": {"dogalgaz_ab": 0.30, "komur": 0.30, "petrol_brent": 0.20, "bakir": 0.20},
    "bugday": {"misir": 0.35, "soya": 0.25, "ure": 0.25, "petrol_brent": 0.15},
    "bakir": {"petrol_brent": 0.40, "dogalgaz_ab": 0.30, "komur": 0.30},
}


def ozellik_matrisi_uret(
    fiyat: pd.Series,
    dis: pd.DataFrame,
    haber: pd.DataFrame,
    gelismis: pd.DataFrame,
    hid: str,
) -> pd.DataFrame:
    lp = np.log(fiyat)
    r1 = lp.diff()
    vol6 = r1.rolling(6, min_periods=3).std().clip(lower=0.01)
    vol12 = r1.rolling(12, min_periods=6).std().clip(lower=0.01)

    s = pd.DataFrame(index=fiyat.index)
    s["r1_lag"] = r1
    s["mom3"] = lp.diff(3)
    s["vol_macd"] = ((lp.rolling(3).mean() - lp.rolling(12).mean()) / (vol12 * np.sqrt(6))).clip(-3.0, 3.0)

    ma60 = lp.rolling(60, min_periods=24).mean()
    sd60 = lp.rolling(60, min_periods=24).std().clip(lower=0.02)
    s["mr60_z"] = -((lp - ma60) / sd60).clip(-3.0, 3.0)

    # Maliyet sepeti spread
    sepet = MALIYET_SEPETI.get(hid, {})
    mevcut = {k: w for k, w in sepet.items() if k in dis.columns and dis[k].notna().sum() > 60}
    if mevcut:
        tw = sum(mevcut.values())
        maliyet_z = pd.Series(0.0, index=lp.index)
        for k, w in mevcut.items():
            x = np.log(dis[k].reindex(lp.index)).ffill()
            mu = x.rolling(60, min_periods=24).mean()
            sd = x.rolling(60, min_periods=24).std().replace(0, np.nan)
            maliyet_z += (w / tw) * ((x - mu) / sd)
        s["cost_spread_z"] = (maliyet_z - (lp - ma60) / sd60).clip(-3.0, 3.0)
        s["maliyet_ivme3"] = maliyet_z.diff(3).clip(-3.0, 3.0)

    # İkame rasyosu
    if not dis.empty:
        ikame_map = {"aluminyum": "bakir", "bakir": "misir", "pamuk": "petrol_brent"}
        ref_col = ikame_map.get(hid)
        if ref_col in dis.columns:
            r_ser = np.log(dis[ref_col].reindex(lp.index) / fiyat).ffill()
            mu_r = r_ser.rolling(60, min_periods=24).mean()
            sd_r = r_ser.rolling(60, min_periods=24).std().replace(0, np.nan)
            s["ikame_rasyo_z"] = ((r_ser - mu_r) / sd_r).clip(-3.0, 3.0)

    # Haber belirsizlik endeksleri
    if not haber.empty:
        for hc in ["epu_haber_endeksi_z", "ticaret_haber_vol_z", "enflasyon_haber_vol_z", "emtia_haber_vol_z"]:
            if hc in haber.columns:
                s[hc] = haber[hc].reindex(lp.index)

    # Gelişmiş sinyaller (Çin M2, ABD Sanayi, Verim Eğrisi, EOM vs Avg, Oynaklık Asimetrisi)
    if not gelismis.empty:
        aday_g = [
            "cin_m2_yoy", "cin_m2_ivme3",
            "abd_sanayi_yoy", "abd_sanayi_ivme3", "abd_10y_2y",
            "oni_iklim", "oni_abs_stres",
            f"{hid}_eom_vs_avg", f"{hid}_vol_asimetri", f"{hid}_ayici_vol",
        ]
        for gc in aday_g:
            if gc in gelismis.columns and gelismis[gc].notna().sum() >= 120:
                s[gc] = gelismis[gc].reindex(lp.index)

    return s


def walk_forward_pls_kantil(
    fiyat: pd.Series,
    dis: pd.DataFrame,
    haber: pd.DataFrame,
    gelismis: pd.DataFrame,
    mevcut_tahmin: pd.DataFrame,
    hid: str,
    h: int,
) -> pd.DataFrame:
    lp = np.log(fiyat)
    X_tum = ozellik_matrisi_uret(fiyat, dis, haber, gelismis, hid)
    y = lp.shift(-h) - lp

    # Mevcut şampiyonların tahminlerini super_hibrit için eşle
    mt_sub = mevcut_tahmin[(mevcut_tahmin["hammadde_id"] == hid) & (mevcut_tahmin["ufuk"] == h)]
    w_mevcut = mt_sub.pivot(index="tarih", columns="model", values="tahmin_log_degisim").reindex(fiyat.index)

    test_idx = X_tum.index[X_tum.index >= TEST_BASLANGIC]
    test_idx = test_idx[: len(test_idx) - h]
    pos = {d: i for i, d in enumerate(X_tum.index)}

    kayit = []
    pls_gecmis_hatalar = []
    qy_gecmis_hatalar = []
    hab_gecmis_hatalar = []

    for t in test_idx:
        i = pos[t]
        tr_bitis = i - h + 1
        if tr_bitis < 72:
            continue

        # i anında dolu olan ve eğitimde yeterli verisi bulunan sütunları dinamik seç
        aktif_cols = [
            c for c in X_tum.columns
            if pd.notna(X_tum.iloc[i][c]) and X_tum[c].iloc[:tr_bitis].notna().sum() >= 60
        ]
        if len(aktif_cols) < 4:
            continue

        Xe = X_tum[aktif_cols].iloc[:tr_bitis]
        ye = y.iloc[:tr_bitis]
        ok = Xe.notna().all(axis=1) & ye.notna()
        if ok.sum() < 60:
            continue

        Xe_ok, ye_ok = Xe.loc[ok], ye.loc[ok]
        # Sıfır varyanslı sütunları çıkar
        aktif_cols = [c for c in aktif_cols if Xe_ok[c].std() > 1e-6]
        Xe_ok = Xe_ok[aktif_cols]
        x_now = X_tum[aktif_cols].iloc[[i]]

        scaler = RobustScaler()
        X_tr_sc = scaler.fit_transform(Xe_ok)
        X_now_sc = scaler.transform(x_now)

        # 1) PLS (Partial Least Squares) - 2 gizli faktörle gürültü sıkıştırma
        n_comp = min(2, X_tr_sc.shape[1])
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_tr_sc, ye_ok.values)
        pred_pls = float(np.ravel(pls.predict(X_now_sc))[0])

        # PLS'in aşırı uç tahminlerini eğitim dağılımına kırp (sızıntısız)
        y_sd = float(ye_ok.std())
        pred_pls = float(np.clip(pred_pls, -2.5 * y_sd, 2.5 * y_sd))

        # 2) Kantil Regresyon (%50 Medyan + %75 Üst Bant) & Kalibre Yön Olasılığı
        try:
            q50 = QuantileRegressor(quantile=0.50, alpha=0.05, solver="highs")
            q50.fit(X_tr_sc, ye_ok.values)
            p50 = float(q50.predict(X_now_sc)[0])

            q75 = QuantileRegressor(quantile=0.75, alpha=0.08, solver="highs")
            q75.fit(X_tr_sc, ye_ok.values)
            p75 = float(q75.predict(X_now_sc)[0])

            y_bin = (ye_ok.values > 0).astype(int)
            clf = LogisticRegression(C=0.2, max_iter=300)
            clf.fit(X_tr_sc, y_bin)
            prob_up = float(clf.predict_proba(X_now_sc)[0, 1])

            # Yukarı yön olasılığı yüksekse (%55+) üst kantile yaklaş, değilse medyanda kal
            ust_agirlik = float(np.clip((prob_up - 0.50) * 1.5, 0.0, 0.45))
            pred_kantil = (1.0 - ust_agirlik) * p50 + ust_agirlik * p75
            pred_kantil = float(np.clip(pred_kantil, -2.5 * y_sd, 2.5 * y_sd))
        except Exception:
            pred_kantil = pred_pls
            prob_up = 0.5

        # 3) Super Hibrit (Yalnızca olgunlaşmış geçmiş test/eğitim hatalarına göre Ters-MSE)
        p_qy = float(w_mevcut["quant_yon_hibrit"].iloc[i]) if ("quant_yon_hibrit" in w_mevcut.columns and pd.notna(w_mevcut["quant_yon_hibrit"].iloc[i])) else pred_pls
        p_hab = float(w_mevcut["haber_hibrit"].iloc[i]) if ("haber_hibrit" in w_mevcut.columns and pd.notna(w_mevcut["haber_hibrit"].iloc[i])) else pred_pls

        # Olgunlaşmış (i - h ve öncesi) hataları kullan (kesinlikle sızıntısız)
        if len(pls_gecmis_hatalar) >= 18 + h:
            m_pls = float(np.mean(pls_gecmis_hatalar[:-h][-36:])) + 1e-6
            m_qy = float(np.mean(qy_gecmis_hatalar[:-h][-36:])) + 1e-6
            m_hab = float(np.mean(hab_gecmis_hatalar[:-h][-36:])) + 1e-6
            invs = np.array([1.0 / m_pls, 1.0 / m_qy, 1.0 / m_hab])
            ws = invs / invs.sum()
            pred_super = float(ws[0] * pred_pls + ws[1] * p_qy + ws[2] * p_hab)
        else:
            pred_super = float((pred_pls + p_qy + p_hab) / 3.0)

        p0 = float(fiyat.iloc[i])
        gercek_fiyat = float(fiyat.iloc[i + h])
        gercek_deg = float(y.iloc[i])

        pls_gecmis_hatalar.append((pred_pls - gercek_deg) ** 2)
        qy_gecmis_hatalar.append((p_qy - gercek_deg) ** 2)
        hab_gecmis_hatalar.append((p_hab - gercek_deg) ** 2)

        for m_ad, dlog in [
            ("pls_makro", pred_pls),
            ("kantil_asimetrik", pred_kantil),
            ("super_hibrit", pred_super),
        ]:
            kayit.append(dict(
                tarih=t.strftime("%Y-%m-%d"),
                hedef_tarih=fiyat.index[i + h].strftime("%Y-%m-%d"),
                hammadde_id=hid,
                ufuk=h,
                model=m_ad,
                tahmin_log_degisim=dlog,
                tahmin_fiyat=p0 * np.exp(dlog),
                gercek_fiyat=gercek_fiyat,
                gercek_log_degisim=gercek_deg,
            ))

    return pd.DataFrame(kayit)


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


def performans_ozeti(con) -> pd.DataFrame:
    tum = pd.read_sql("SELECT * FROM tahmin", con, parse_dates=["tarih"])
    aday_modeller = [
        "ar1_working", "ridge_dis", "hibrit_ensemble",
        "quant_yon_hibrit", "haber_hibrit",
        "pls_makro", "kantil_asimetrik", "super_hibrit"
    ]
    satirlar = []

    for (hid, h), g in tum.groupby(["hammadde_id", "ufuk"]):
        w = g.pivot(index="tarih", columns="model", values="tahmin_log_degisim")
        if "naif" not in w.columns:
            continue
        mevcut_m = [m for m in aday_modeller if m in w.columns]
        w = w.dropna(subset=["naif"] + [m for m in ["quant_yon_hibrit"] if m in w.columns])
        gercek = g.drop_duplicates("tarih").set_index("tarih")["gercek_log_degisim"].reindex(w.index)

        sok_mask = (w.index >= SOK_BAS) & (w.index <= SOK_BIT)
        e_naif = (w["naif"] - gercek) ** 2
        e_ar1 = (w["ar1_working"] - gercek) ** 2 if "ar1_working" in w.columns else e_naif

        for m in mevcut_m:
            valid = w[m].notna() & gercek.notna()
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
    if not DB.exists():
        raise FileNotFoundError("Önce 18_gelismis_hibrit_tahmin.py çalıştırılmalıdır.")

    dis_tum = pd.read_csv(DIS_CSV, parse_dates=["tarih"], index_col="tarih") if DIS_CSV.exists() else pd.DataFrame()
    haber_tum = pd.read_csv(HABER_CSV, parse_dates=["tarih"], index_col="tarih") if HABER_CSV.exists() else pd.DataFrame()
    gel_tum = pd.read_csv(GELISMIS_CSV, parse_dates=["tarih"], index_col="tarih") if GELISMIS_CSV.exists() else pd.DataFrame()

    with sqlite3.connect(DB) as con:
        fiy = pd.read_sql("SELECT tarih, hammadde_id, fiyat_usd_ton FROM fiyat", con, parse_dates=["tarih"])
        mevcut_tah = pd.read_sql("SELECT * FROM tahmin", con, parse_dates=["tarih"])

        yeni_parcalar = []
        for hid, g in fiy.groupby("hammadde_id"):
            s = g.set_index("tarih")["fiyat_usd_ton"].sort_index()
            for h in HORIZONLAR:
                print(f"PLS & Kantil Eğitiliyor: {hid:10s} | Ufuk: {h} ay ...")
                df_y = walk_forward_pls_kantil(s, dis_tum, haber_tum, gel_tum, mevcut_tah, hid, h)
                yeni_parcalar.append(df_y)

        yeni_df = pd.concat(yeni_parcalar, ignore_index=True)
        silinecek = ("pls_makro", "kantil_asimetrik", "super_hibrit")
        con.execute(f"DELETE FROM tahmin WHERE model IN {silinecek}")
        yeni_df.to_sql("tahmin", con, if_exists="append", index=False)

        ozet = performans_ozeti(con)

    ozet.to_csv(CIKTI_CSV, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 120)
    print("\n=== FAZ 2: PLS, KANTİL VE SUPER HİBRİT KARŞILAŞTIRMA SONUÇLARI ===")
    print(ozet.to_string(index=False))
    print(f"\nKaydedildi: {CIKTI_CSV}")


if __name__ == "__main__":
    main()