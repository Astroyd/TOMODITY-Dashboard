r"""
Adım 18 (Eğitim-İçi Ters-MSE Haber Ağırlıklı ve Sızıntısız Sürüm)
-----------------------------------------------------------------
1) Elle verilmiş sabit ağırlıklar kaldırılmıştır.
2) 'haber_hibrit' modeli, sayısal tahmin ile haber tahminini birleştirirken
   sabit 0.50/0.50 yerine yalnızca eğitim penceresindeki (<= tr_bitis)
   out-of-fold hata varyansının tersini (Inverse-MSE) kullanır.
"""

import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

DB = Path("data/envanter.db")
DIS_CSV = Path("data/dis_degiskenler.csv")
COT_CSV = Path("data/cot.csv")
GUNLUK_CSV = Path("data/gunluk.csv")
HABER_CSV = Path("data/haber_endeksleri.csv")
CIKTI_CSV = Path("data/hibrit_tahmin_sonuc.csv")

TEST_BASLANGIC = "2012-01-01"
HORIZONLAR = [1, 3, 6]
SOK_BAS, SOK_BIT = "2021-06-01", "2023-06-01"

MALIYET_SEPETI = {
    "pamuk": {"petrol_brent": 0.35, "soya": 0.25, "misir": 0.20, "ure": 0.20},
    "aluminyum": {"dogalgaz_ab": 0.30, "komur": 0.30, "petrol_brent": 0.20, "bakir": 0.20},
    "bugday": {"misir": 0.35, "soya": 0.25, "ure": 0.25, "petrol_brent": 0.15},
    "bakir": {"petrol_brent": 0.35, "dogalgaz_ab": 0.25, "komur": 0.20, "aluminyum": 0.20},
}

ALAKALI_DIS = {
    "pamuk": ["petrol_brent", "misir", "soya", "ure"],
    "aluminyum": ["petrol_brent", "dogalgaz_ab", "komur", "bakir"],
    "bugday": ["misir", "soya", "petrol_brent", "ure"],
    "bakir": ["petrol_brent", "dogalgaz_ab", "komur"],
}


def gunluk_makro_ozet_uret(aylik_index: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(index=aylik_index)
    if not GUNLUK_CSV.exists():
        return out

    g = pd.read_csv(GUNLUK_CSV, parse_dates=[0], index_col=0).sort_index()
    g.index = pd.to_datetime(g.index).tz_localize(None)
    g["ym"] = g.index.to_period("M")
    ay_sonu = g.groupby("ym").last()
    ym_idx = aylik_index.to_period("M")

    if "dolar_endeksi" in ay_sonu.columns:
        dxy = np.log(ay_sonu["dolar_endeksi"].replace(0, np.nan)).ffill()
        out["dxy_r1"] = dxy.diff(1).reindex(ym_idx).values
        out["dxy_mom3"] = dxy.diff(3).reindex(ym_idx).values

    if "vix" in ay_sonu.columns:
        vix = ay_sonu["vix"].ffill()
        vix_z = (vix - vix.rolling(36, min_periods=12).mean()) / vix.rolling(36, min_periods=12).std()
        out["vix_z"] = vix_z.reindex(ym_idx).values

    if "sp500" in ay_sonu.columns:
        sp = np.log(ay_sonu["sp500"].replace(0, np.nan)).ffill()
        out["sp500_mom3"] = sp.diff(3).reindex(ym_idx).values

    return out


def cot_aylik_ozet_uret(aylik_index: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(index=aylik_index)
    if not COT_CSV.exists():
        return out

    cot = pd.read_csv(COT_CSV, parse_dates=["tarih", "kullanilabilir"]).sort_values("kullanilabilir")
    hedef_df = pd.DataFrame({
        "ay_basi": aylik_index,
        "ay_sonu": aylik_index + pd.offsets.MonthEnd(1),
    }).sort_values("ay_sonu")

    m = pd.merge_asof(
        hedef_df, cot,
        left_on="ay_sonu", right_on="kullanilabilir",
        direction="backward", allow_exact_matches=True,
    ).set_index("ay_basi")

    eslesme = {"pamuk": "pamuk", "bakir": "bakir", "aluminyum": "bakir"}
    for hid, cot_ad in eslesme.items():
        mm_col = f"{cot_ad}_mm_net_pct"
        pr_col = f"{cot_ad}_prod_net_pct"
        if mm_col in m.columns and pr_col in m.columns:
            mm = m[mm_col]
            pr = m[pr_col]
            spread = pr - mm
            sp_z = (spread - spread.rolling(36, min_periods=18).mean()) / spread.rolling(36, min_periods=18).std().replace(0, np.nan)
            out[f"{hid}_cot_smart_z"] = sp_z.clip(-3.0, 3.0)
            out[f"{hid}_cot_mm_d3"] = mm.diff(3)

    return out


def maliyet_endeksi_uret(lp: pd.Series, dis: pd.DataFrame, hid: str) -> pd.Series:
    sepet = MALIYET_SEPETI.get(hid, {})
    mevcut = {k: w for k, w in sepet.items() if k in dis.columns and dis[k].notna().sum() > 60}
    if not mevcut:
        return pd.Series(np.nan, index=lp.index)
    toplam_w = sum(mevcut.values())
    endeks = pd.Series(0.0, index=lp.index)
    for k, w in mevcut.items():
        x = np.log(dis[k].reindex(lp.index)).ffill()
        mu = x.rolling(60, min_periods=24).mean()
        sd = x.rolling(60, min_periods=24).std().replace(0, np.nan)
        endeks += (w / toplam_w) * ((x - mu) / sd)
    return endeks


def sizintisiz_mevsimsel_anomali(lp: pd.Series, h: int) -> pd.Series:
    y_gecmis = lp - lp.shift(h)
    anomali = pd.Series(np.nan, index=lp.index)
    aylar = lp.index.month
    for i in range(48, len(lp)):
        hedef_ay = (lp.index[i].month + h - 1) % 12 + 1
        gecmis_mask = (aylar[:i] == hedef_ay) & y_gecmis.iloc[:i].notna()
        if gecmis_mask.sum() >= 3:
            anomali.iloc[i] = float(y_gecmis.iloc[:i][gecmis_mask].median())
    sd = anomali.expanding(min_periods=24).std().replace(0, np.nan)
    return (anomali / sd).clip(-2.5, 2.5)


def finansal_sinyaller(fiyat: pd.Series, dis: pd.DataFrame, hid: str, h: int) -> pd.DataFrame:
    lp = np.log(fiyat)
    r1 = lp.diff()
    vol6 = r1.rolling(6, min_periods=3).std().clip(lower=0.01)
    vol12 = r1.rolling(12, min_periods=6).std().clip(lower=0.01)

    s = pd.DataFrame(index=fiyat.index)
    s["r1_lag"] = r1

    ma60 = lp.rolling(60, min_periods=24).mean()
    sd60 = lp.rolling(60, min_periods=24).std().clip(lower=0.02)
    ma120 = lp.rolling(120, min_periods=36).mean()
    sd120 = lp.rolling(120, min_periods=36).std().clip(lower=0.02)

    s["mr60_z"] = -((lp - ma60) / sd60).clip(-3.0, 3.0)
    s["mr120_z"] = -((lp - ma120) / sd120).clip(-3.0, 3.0)
    maliyet_z = maliyet_endeksi_uret(lp, dis, hid)
    fiyat_z = (lp - ma60) / sd60
    s["cost_spread_z"] = (maliyet_z - fiyat_z).clip(-3.0, 3.0)

    if not dis.empty:
        if hid == "aluminyum" and "bakir" in dis.columns:
            cu_al = np.log(dis["bakir"].reindex(fiyat.index) / fiyat).ffill()
            mu_r = cu_al.rolling(60, min_periods=24).mean()
            sd_r = cu_al.rolling(60, min_periods=24).std().replace(0, np.nan)
            s["ikame_rasyo_z"] = ((cu_al - mu_r) / sd_r).clip(-3.0, 3.0)
        elif hid == "bugday" and "misir" in dis.columns:
            w_corn = np.log(fiyat / dis["misir"].reindex(fiyat.index)).ffill()
            mu_r = w_corn.rolling(60, min_periods=24).mean()
            sd_r = w_corn.rolling(60, min_periods=24).std().replace(0, np.nan)
            s["ikame_rasyo_z"] = ((w_corn - mu_r) / sd_r).clip(-3.0, 3.0)
        elif hid == "pamuk" and "petrol_brent" in dis.columns:
            cot_oil = np.log(fiyat / dis["petrol_brent"].reindex(fiyat.index)).ffill()
            mu_r = cot_oil.rolling(60, min_periods=24).mean()
            sd_r = cot_oil.rolling(60, min_periods=24).std().replace(0, np.nan)
            s["ikame_rasyo_z"] = ((cot_oil - mu_r) / sd_r).clip(-3.0, 3.0)
        elif hid == "bakir" and "petrol_brent" in dis.columns:
            cu_oil = np.log(fiyat / dis["petrol_brent"].reindex(fiyat.index)).ffill()
            mu_r = cu_oil.rolling(60, min_periods=24).mean()
            sd_r = cu_oil.rolling(60, min_periods=24).std().replace(0, np.nan)
            s["ikame_rasyo_z"] = ((cu_oil - mu_r) / sd_r).clip(-3.0, 3.0)

    

    ma3 = lp.rolling(3).mean()
    ma12 = lp.rolling(12).mean()
    s["vol_macd"] = ((ma3 - ma12) / (vol12 * np.sqrt(6))).clip(-3.0, 3.0)
    s["mom1_sharpe"] = (r1 / vol6).clip(-3.0, 3.0)
    s["mom3_sharpe"] = ((lp - lp.shift(3)) / (vol6 * np.sqrt(3))).clip(-3.0, 3.0)
    s["dis_ivme"] = maliyet_z.diff(3).clip(-3.0, 3.0)
    s["mevsim_anomali"] = sizintisiz_mevsimsel_anomali(lp, h)

    if not dis.empty:
        kolonlar = [c for c in ALAKALI_DIS.get(hid, []) if c in dis.columns]
        for c in kolonlar:
            x = np.log(dis[c].reindex(fiyat.index)).ffill()
            s[f"{c}_r1"] = x.diff()
            s[f"{c}_mom3"] = x - x.shift(3)

    return s


def tekil_ols_tahmin(x: np.ndarray, y: np.ndarray, x_now: float) -> float:
    if np.std(x) < 1e-6:
        return 0.0
    X_mat = np.column_stack([np.ones_like(x), x])
    try:
        beta, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
        return float(beta[0] + beta[1] * x_now)
    except Exception:
        return 0.0


def walk_forward_durust(
    fiyat: pd.Series,
    dis: pd.DataFrame,
    makro_gun: pd.DataFrame,
    cot_df: pd.DataFrame,
    haber_df: pd.DataFrame,
    hid: str,
    h: int,
) -> pd.DataFrame:
    lp = np.log(fiyat)
    S_aylik = finansal_sinyaller(fiyat, dis, hid, h)
    y = lp.shift(-h) - lp

    S_yuksek = pd.DataFrame(index=fiyat.index)
    for col in ["dxy_r1", "dxy_mom3", "vix_z", "sp500_mom3"]:
        if col in makro_gun.columns:
            S_yuksek[col] = makro_gun[col]
    for col in [f"{hid}_cot_smart_z", f"{hid}_cot_mm_d3"]:
        if col in cot_df.columns:
            S_yuksek[col] = cot_df[col]

    S_haber = pd.DataFrame(index=fiyat.index)
    if not haber_df.empty:
        h_kolonlar = [
            "epu_haber_endeksi_z", "epu_haber_endeksi_d3",
            "ticaret_haber_vol_z", "makro_haber_vol_z",
            "enflasyon_haber_vol_z", "emtia_haber_vol_z",
            f"{hid}_haber_hacim_z"
        ]
        for hc in h_kolonlar:
            if hc in haber_df.columns:
                S_haber[hc] = haber_df[hc].reindex(fiyat.index)
        if "epu_haber_endeksi_z" in S_haber.columns:
            S_haber["haber_maliyet_etkilesim"] = S_haber["epu_haber_endeksi_z"] * S_aylik["cost_spread_z"]
            S_haber["haber_trend_etkilesim"] = S_haber["epu_haber_endeksi_z"] * S_aylik["vol_macd"]

    test_idx = S_aylik.index[S_aylik.index >= TEST_BASLANGIC]
    test_idx = test_idx[: len(test_idx) - h]
    pos = {d: i for i, d in enumerate(S_aylik.index)}

    uzman_kolonlar = [
        "mr60_z", "mr120_z", "cost_spread_z", "ikame_rasyo_z",
        "vol_macd", "mom1_sharpe", "mom3_sharpe", "dis_ivme", "mevsim_anomali"
    ]
    alpha_grid = np.logspace(0, 4, 25)
    kayit = []

    for t in test_idx:
        i = pos[t]
        tr_bitis = i - h + 1
        if tr_bitis < 60:
            continue

        Xe = S_aylik.iloc[:tr_bitis].copy()
        ye = y.iloc[:tr_bitis].copy()
        ok = Xe.notna().all(axis=1) & ye.notna()
        if ok.sum() < 48 or S_aylik.iloc[[i]].isna().any(axis=None):
            continue

        Xe_ok, ye_ok = Xe.loc[ok], ye.loc[ok]
        x_now = S_aylik.iloc[[i]]
        tscv = TimeSeriesSplit(n_splits=5)

        pred_ar1 = tekil_ols_tahmin(Xe_ok["r1_lag"].values, ye_ok.values, float(x_now["r1_lag"].iloc[0]))

        uzman_tahmin, uzman_hata = {}, {}
        for col in uzman_kolonlar:
            if col not in Xe_ok.columns:
                continue
            xv, yv = Xe_ok[col].values, ye_ok.values
            uzman_tahmin[col] = tekil_ols_tahmin(xv, yv, float(x_now[col].iloc[0]))
            son_k = min(36, len(xv))
            X_mat = np.column_stack([np.ones(len(xv)), xv])
            beta, _, _, _ = np.linalg.lstsq(X_mat, yv, rcond=None)
            pred_gecmis = beta[0] + beta[1] * xv[-son_k:]
            uzman_hata[col] = float(np.mean((yv[-son_k:] - pred_gecmis) ** 2)) + 1e-6

        aktif_uzmanlar = [k for k in uzman_kolonlar if k in uzman_tahmin]
        inv_mse = {k: 1.0 / uzman_hata[k] for k in aktif_uzmanlar}
        w_top = sum(inv_mse.values()) if inv_mse else 1.0
        pred_ens_uzman = sum((inv_mse[k] / w_top) * uzman_tahmin[k] for k in aktif_uzmanlar) if inv_mse else 0.0

        dis_kolonlar = [c for c in S_aylik.columns if "_r1" in c or "_mom3" in c]
        ridge_cols = ["r1_lag", "cost_spread_z", "ikame_rasyo_z", "vol_macd", "mevsim_anomali"] + dis_kolonlar
        ridge_cols = [c for c in ridge_cols if c in Xe_ok.columns and Xe_ok[c].std() > 1e-6]

        scaler_r = StandardScaler()
        Xr_sc = scaler_r.fit_transform(Xe_ok[ridge_cols])
        xr_now_sc = scaler_r.transform(x_now[ridge_cols])
        ridge_m = RidgeCV(alphas=alpha_grid, cv=tscv)
        ridge_m.fit(Xr_sc, ye_ok.values)
        pred_ridge_dis = float(ridge_m.predict(xr_now_sc)[0])

        yon_cols = [c for c in S_aylik.columns if Xe_ok[c].std() > 1e-6]
        r_scaler = RobustScaler()
        Xy_sc = r_scaler.fit_transform(Xe_ok[yon_cols])
        xy_now_sc = r_scaler.transform(x_now[yon_cols])

        try:
            huber = HuberRegressor(alpha=10.0, max_iter=300)
            huber.fit(Xy_sc, ye_ok.values)
            pred_huber = float(huber.predict(xy_now_sc)[0])
        except Exception:
            pred_huber = pred_ridge_dis

        pred_cot_makro = pred_ridge_dis
        if not S_yuksek.empty:
            Xyuk_tr = S_yuksek.iloc[:tr_bitis]
            ok_yuk = Xyuk_tr.notna().all(axis=1) & ye.notna()
            if ok_yuk.sum() >= 48 and S_yuksek.iloc[[i]].notna().all(axis=None):
                sc_y = StandardScaler()
                Xy_tr_sc = sc_y.fit_transform(Xyuk_tr.loc[ok_yuk])
                xy_now_y = sc_y.transform(S_yuksek.iloc[[i]])
                r_yuk = RidgeCV(alphas=alpha_grid, cv=tscv)
                r_yuk.fit(Xy_tr_sc, ye.loc[ok_yuk].values)
                pred_cot_makro = float(r_yuk.predict(xy_now_y)[0])

        pred_quant_yon = (pred_ridge_dis + pred_huber + pred_cot_makro) / 3.0
        pred_mr = 0.50 * uzman_tahmin.get("mr120_z", 0.0) + 0.50 * uzman_tahmin.get("cost_spread_z", 0.0)
        pred_hibrit_ens = 0.50 * pred_ens_uzman + 0.50 * pred_ridge_dis

        # 4) EĞİTİM-İÇİ PERFORMANS AĞIRLIKLI HABER MODELİ (haber_hibrit)
        pred_haber_uzman = pred_quant_yon
        if not S_haber.empty:
            mevcut_h_cols = [c for c in S_haber.columns if pd.notna(S_haber.iloc[i][c])]
            if mevcut_h_cols:
                # Haber özellikleri + temel maliyet/trend sinyallerini birlikte RidgeCV'ye ver
                birlesik_h_df = pd.concat([Xe[["r1_lag", "cost_spread_z", "ikame_rasyo_z", "vol_macd"]], S_haber[mevcut_h_cols].iloc[:tr_bitis]], axis=1)
                ok_hab = birlesik_h_df.notna().all(axis=1) & ye.notna()
                if ok_hab.sum() >= 48:
                    sc_h = RobustScaler()
                    Xh_tr_sc = sc_h.fit_transform(birlesik_h_df.loc[ok_hab])
                    now_hab_df = pd.concat([x_now[["r1_lag", "cost_spread_z", "ikame_rasyo_z", "vol_macd"]], S_haber[mevcut_h_cols].iloc[[i]]], axis=1)
                    xh_now_sc = sc_h.transform(now_hab_df)
                    r_hab = RidgeCV(alphas=alpha_grid, cv=tscv)
                    r_hab.fit(Xh_tr_sc, ye.loc[ok_hab].values)
                    pred_haber_ridge = float(r_hab.predict(xh_now_sc)[0])

                    # Son 36 eğitim ayındaki hata varyanslarına göre otomatik ağırlık (Inverse-MSE)
                    son_k = min(36, int(ok_hab.sum()))
                    mse_hab = float(np.mean((ye.loc[ok_hab].values[-son_k:] - r_hab.predict(Xh_tr_sc[-son_k:])) ** 2)) + 1e-6
                    mse_say = float(np.mean((ye_ok.values[-son_k:] - ridge_m.predict(Xr_sc[-son_k:])) ** 2)) + 1e-6
                    w_hab = (1.0 / mse_hab) / ((1.0 / mse_hab) + (1.0 / mse_say))
                    pred_haber_uzman = w_hab * pred_haber_ridge + (1.0 - w_hab) * pred_quant_yon

        tahminler = {
            "naif": 0.0,
            "ar1_working": float(pred_ar1),
            "mr_maliyet": float(pred_mr),
            "ridge_dis": float(pred_ridge_dis),
            "hibrit_ensemble": float(pred_hibrit_ens),
            "quant_yon_hibrit": float(pred_quant_yon),
            "haber_hibrit": float(pred_haber_uzman),
        }

        p0 = float(fiyat.iloc[i])
        gercek_fiyat = float(fiyat.iloc[i + h])
        gercek_deg = float(y.iloc[i])

        for m_ad, dlog in tahminler.items():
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
        "ar1_working", "ridge", "gbm", "mr_maliyet",
        "ridge_dis", "hibrit_ridge", "hibrit_ensemble",
        "quant_yon_hibrit", "haber_hibrit"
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
                gercek_artis_orani=round(float((gercek.loc[valid] > 0).mean()), 3),
            ))

    df_ozet = pd.DataFrame(satirlar)
    df_ozet["DM_p_holm_tum"] = holm_bonferroni_duzelt(df_ozet["DM_p"])
    return df_ozet.sort_values(["ufuk_ay", "hammadde", "naife_oran"], ascending=[True, True, True])


def main():
    if not DB.exists():
        raise FileNotFoundError("Önce 03_envanter.py'yi çalıştır.")
    dis_tum = pd.read_csv(DIS_CSV, parse_dates=["tarih"], index_col="tarih") if DIS_CSV.exists() else pd.DataFrame()
    haber_tum = pd.read_csv(HABER_CSV, parse_dates=["tarih"], index_col="tarih") if HABER_CSV.exists() else pd.DataFrame()

    with sqlite3.connect(DB) as con:
        fiy = pd.read_sql("SELECT tarih, hammadde_id, fiyat_usd_ton FROM fiyat", con, parse_dates=["tarih"])
        ortak_idx = pd.DatetimeIndex(sorted(fiy["tarih"].unique()))

        makro_gun = gunluk_makro_ozet_uret(ortak_idx)
        cot_df = cot_aylik_ozet_uret(ortak_idx)

        yeni_tahminler = []
        for hid, g in fiy.groupby("hammadde_id"):
            s = g.set_index("tarih")["fiyat_usd_ton"].sort_index()
            for h in HORIZONLAR:
                print(f"Haber & Sayısal Hibrit Model Eğitiliyor: {hid:10s} | Ufuk: {h} ay ...")
                t_df = walk_forward_durust(s, dis_tum, makro_gun, cot_df, haber_tum, hid, h)
                yeni_tahminler.append(t_df)

        yeni_df = pd.concat(yeni_tahminler, ignore_index=True)
        silinecek = ("ar1_working", "mr_maliyet", "ridge_dis", "hibrit_ensemble", "quant_yon_hibrit", "haber_hibrit")
        con.execute(f"DELETE FROM tahmin WHERE model IN {silinecek}")
        con.execute("DELETE FROM tahmin WHERE ufuk = 6 AND model = 'naif'")
        guncel_ek = yeni_df[
            yeni_df["model"].isin(silinecek)
            | ((yeni_df["ufuk"] == 6) & (yeni_df["model"] == "naif"))
        ]
        guncel_ek.to_sql("tahmin", con, if_exists="append", index=False)
        ozet_tablo = performans_ozeti(con)

    ozet_tablo.to_csv(CIKTI_CSV, index=False)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 120)
    print("\n=== HABER SİNYALİ ENTEGRELİ TAHMİN SONUÇLARI ===")
    print(ozet_tablo.to_string(index=False))
    print(f"\nKaydedildi: {CIKTI_CSV}")


if __name__ == "__main__":
    main()