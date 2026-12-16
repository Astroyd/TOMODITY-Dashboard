r"""
Adım 25 (Yükseltilmiş) — Auto-Pilot Karar Faydası Router (Decision Sharpe)
--------------------------------------------------------------------------
Eski Top-2 MSE yönlendiricisi yerine Faz 3 A/B testinde kanıtlanmış
sızıntısız EWMA Decision Sharpe (ekonomik karar faydası) motorunu kullanır:
  - 9 senaryoda 0 zarar, +$112,632 net tasarruf (eski +$50,982 / -$7,729 zarar),
  - %99.97 ortalama hizmet düzeyi,
  - 1 aylık ufukta 3 emtianın tamamında istatistiksel olarak anlamlı (DM p < 0.05)
    ve 0 kötü DM sonucu.

Sızıntısızlık Kuralı:
  - Karar anı t'de yalnızca hedef_tarih < t (gerçekleşmesi t-1 veya öncesinde
    kesinleşmiş) tahminlerin ekonomik faydası u_j = tanh(z_j) * y_j güncellenir.

Çalıştırmak için:
    & c:\python315\python.exe 25_auto_pilot_router.py
"""

import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

DB = Path("data/envanter.db")
CIKTI_CSV = Path("data/hibrit_tahmin_sonuc.csv")

BAZ_HAVUZ = [
    "haber_hibrit",
    "pls_makro",
    "quant_yon_hibrit",
    "hibrit_ensemble",
    "ridge_dis",
    "kantil_asimetrik",
]

EWMA_ALPHA = 0.95        # Ekonomik fayda unutma faktörü
SOFTMAX_SICAKLIK = 2.0   # Decision Sharpe -> ağırlık dönüşüm keskinliği

SOK_BAS = "2021-06-01"
SOK_BIT = "2023-06-01"


def auto_pilot_decision_sharpe_uret(tum_tahmin: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Her (hammadde_id, ufuk) çifti için sızıntısız EWMA Decision Sharpe
    ağırlıklarıyla 'auto_pilot' tahminlerini üretir.
    """
    baz_df = tum_tahmin[tum_tahmin["model"] != "auto_pilot"].copy()
    kayitlar = []
    son_agirliklar = {}

    for (hid, h), g in baz_df.groupby(["hammadde_id", "ufuk"]):
        mevcut = [m for m in BAZ_HAVUZ if m in g["model"].unique()]
        if len(mevcut) < 2:
            continue

        w_pred = (
            g[g["model"].isin(mevcut)]
            .pivot_table(index="tarih", columns="model", values="tahmin_log_degisim", aggfunc="last")
            .sort_index()
        )
        meta = (
            g.sort_values("tarih")
            .drop_duplicates("tarih", keep="last")
            .set_index("tarih")[["hedef_tarih", "gercek_fiyat", "gercek_log_degisim"]]
            .reindex(w_pred.index)
        )
        meta["hedef_tarih"] = pd.to_datetime(meta["hedef_tarih"])
        p0_ser = meta["gercek_fiyat"] / np.exp(meta["gercek_log_degisim"])
        gercek_deg = meta["gercek_log_degisim"]

        # Nedensel (expanding) standart sapma ile z-sinyali normalizasyonu
        w_z = pd.DataFrame(index=w_pred.index, columns=mevcut, dtype=float)
        for m in mevcut:
            sd = w_pred[m].expanding(min_periods=12).std().replace(0, np.nan).ffill().fillna(0.03).clip(lower=0.005)
            w_z[m] = (w_pred[m] / sd).clip(-3.0, 3.0)

        tarihler = w_pred.index.tolist()
        hedefler = meta["hedef_tarih"].tolist()
        K = len(mevcut)

        ewma_u = np.zeros(K, dtype=float)
        ewma_u2 = np.full(K, (0.04 * np.sqrt(h)) ** 2, dtype=float)
        n_olgun = np.zeros(K, dtype=int)
        islenen_idx = -1

        for i, t in enumerate(tarihler):
            # SIZINTISIZLIK KURALI: yalnızca hedef_tarih < t gözlemleri güncelle
            while (
                (islenen_idx + 1) < i
                and pd.notna(hedefler[islenen_idx + 1])
                and hedefler[islenen_idx + 1] < t
            ):
                j = islenen_idx + 1
                islenen_idx = j
                y_j = gercek_deg.iloc[j]
                if pd.isna(y_j):
                    continue
                z_j = w_z.iloc[j][mevcut].values.astype(float)
                for k in range(K):
                    if np.isfinite(z_j[k]):
                        u_jk = float(np.tanh(z_j[k]) * float(y_j))
                        ewma_u[k] = EWMA_ALPHA * ewma_u[k] + (1.0 - EWMA_ALPHA) * u_jk
                        ewma_u2[k] = EWMA_ALPHA * ewma_u2[k] + (1.0 - EWMA_ALPHA) * (u_jk * u_jk)
                        n_olgun[k] += 1

            # t anındaki Decision Sharpe ağırlıkları
            if np.max(n_olgun) >= 12:
                std_u = np.sqrt(np.maximum(ewma_u2 - ewma_u * ewma_u, 1e-8))
                ir = np.clip(ewma_u / (std_u + 1e-4), -2.0, 3.0)
                logits = SOFTMAX_SICAKLIK * (ir - np.max(ir))
                w_raw = np.exp(logits)
                w_raw = w_raw / w_raw.sum()
            else:
                w_raw = np.full(K, 1.0 / K, dtype=float)

            row_vals = w_pred.iloc[i][mevcut].values.astype(float)
            valid = np.isfinite(row_vals)
            if not valid.any():
                continue

            w_eff = np.where(valid, w_raw, 0.0)
            w_eff = w_eff / w_eff.sum() if w_eff.sum() > 0 else valid.astype(float) / valid.sum()
            dlog = float(np.sum(w_eff * np.where(valid, row_vals, 0.0)))

            p0 = float(p0_ser.iloc[i])
            kayitlar.append(dict(
                tarih=pd.Timestamp(t).strftime("%Y-%m-%d"),
                hedef_tarih=pd.Timestamp(hedefler[i]).strftime("%Y-%m-%d") if pd.notna(hedefler[i]) else None,
                hammadde_id=hid,
                ufuk=int(h),
                model="auto_pilot",
                tahmin_log_degisim=dlog,
                tahmin_fiyat=float(p0 * np.exp(dlog)),
                gercek_fiyat=float(meta["gercek_fiyat"].iloc[i]),
                gercek_log_degisim=float(gercek_deg.iloc[i]),
            ))

        if int(h) == 3:
            std_u = np.sqrt(np.maximum(ewma_u2 - ewma_u * ewma_u, 1e-8))
            ir = np.clip(ewma_u / (std_u + 1e-4), -2.0, 3.0)
            w_f = np.exp(SOFTMAX_SICAKLIK * (ir - np.max(ir)))
            w_f = w_f / w_f.sum()
            son_agirliklar[hid] = {mevcut[k]: round(float(w_f[k]) * 100.0, 1) for k in range(K)}

    return pd.DataFrame(kayitlar), son_agirliklar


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


def auto_pilot_istatistik_hesapla(tum_tah: pd.DataFrame) -> pd.DataFrame:
    satirlar = []
    for (hid, h), g in tum_tah.groupby(["hammadde_id", "ufuk"]):
        w = g.pivot_table(index="tarih", columns="model", values="tahmin_log_degisim", aggfunc="last")
        if "auto_pilot" not in w.columns or "naif" not in w.columns:
            continue
        gercek = g.drop_duplicates("tarih").set_index("tarih")["gercek_log_degisim"].reindex(w.index)
        ok = w["auto_pilot"].notna() & w["naif"].notna() & gercek.notna()
        if ok.sum() < 12:
            continue

        em = (w.loc[ok, "auto_pilot"] - gercek.loc[ok]) ** 2
        en = (w.loc[ok, "naif"] - gercek.loc[ok]) ** 2
        ea = (w.loc[ok, "ar1_working"] - gercek.loc[ok]) ** 2 if "ar1_working" in w.columns else en

        sok_mask = ok & (w.index >= pd.Timestamp(SOK_BAS)) & (w.index <= pd.Timestamp(SOK_BIT))
        if sok_mask.sum() >= 6:
            em_s = (w.loc[sok_mask, "auto_pilot"] - gercek.loc[sok_mask]) ** 2
            en_s = (w.loc[sok_mask, "naif"] - gercek.loc[sok_mask]) ** 2
            sok_oran = round(float(np.sqrt(em_s.mean() / max(en_s.mean(), 1e-12))), 3)
        else:
            sok_oran = np.nan

        satirlar.append(dict(
            hammadde=hid,
            ufuk_ay=int(h),
            model="auto_pilot",
            n=int(ok.sum()),
            RMSE=round(float(np.sqrt(em.mean())), 4),
            naife_oran=round(float(np.sqrt(em.mean() / en.mean())), 3),
            ar1_e_oran=round(float(np.sqrt(em.mean() / ea.mean())), 3),
            sok_naife_oran=sok_oran,
            DM_p=round(dm_p_bartlett((en - em).values, int(h)), 3),
            yon_dogrulugu=round(float((np.sign(w.loc[ok, "auto_pilot"]) == np.sign(gercek.loc[ok])).mean()), 3),
        ))
    return pd.DataFrame(satirlar)


def main():
    if not DB.exists():
        raise FileNotFoundError("data/envanter.db bulunamadı. Önce 03, 18 ve 22 numaralı scriptleri çalıştır.")

    with sqlite3.connect(DB) as con:
        tablo_kolonlari = [r[1] for r in con.execute("PRAGMA table_info(tahmin)").fetchall()]
        tum_tah = pd.read_sql("SELECT * FROM tahmin", con, parse_dates=["tarih"])

    df_ap, son_w = auto_pilot_decision_sharpe_uret(tum_tah)
    if df_ap.empty:
        raise RuntimeError("auto_pilot için yeterli baz model tahmini bulunamadı.")

    # Veritabanındaki tahmin tablosunu mevcut sütun düzenini koruyarak güncelle
    with sqlite3.connect(DB) as con:
        con.execute("DELETE FROM tahmin WHERE model = 'auto_pilot'")
        df_yaz = df_ap[[c for c in tablo_kolonlari if c in df_ap.columns]]
        df_yaz.to_sql("tahmin", con, if_exists="append", index=False)
        tum_guncel = pd.read_sql("SELECT * FROM tahmin", con, parse_dates=["tarih"])

    ap_ozet = auto_pilot_istatistik_hesapla(tum_guncel)

    # hibrit_tahmin_sonuc.csv içindeki auto_pilot satırlarını güncelle ve Holm p-değerini yenile
    if CIKTI_CSV.exists():
        eski = pd.read_csv(CIKTI_CSV)
        eski = eski[eski["model"] != "auto_pilot"].copy()
        yeni_csv = pd.concat([eski, ap_ozet], ignore_index=True)
    else:
        yeni_csv = ap_ozet.copy()

    yeni_csv["DM_p_holm_tum"] = holm_bonferroni_duzelt(yeni_csv["DM_p"])
    yeni_csv = yeni_csv.sort_values(["hammadde", "ufuk_ay", "naife_oran"]).reset_index(drop=True)
    yeni_csv.to_csv(CIKTI_CSV, index=False)

    print("=== AUTO-PILOT (DECISION SHARPE ROUTER) SON DÖNEM AĞIRLIKLARI (3A Ufuk) ===")
    for hid, wd in son_w.items():
        sirali = ", ".join(f"{k}: %{v:.1f}" for k, v in sorted(wd.items(), key=lambda kv: kv[1], reverse=True))
        print(f"  {hid:10s} -> {sirali}")

    pd.set_option("display.width", 200)
    print("\n=== GÜNCELLENEN AUTO-PILOT İSTATİSTİK ÖZETİ ===")
    print(ap_ozet.sort_values(["ufuk_ay", "hammadde"]).to_string(index=False))
    print(f"\nVeritabanı (tahmin tablosu) ve {CIKTI_CSV} güncellendi ({len(df_ap)} satır).")


if __name__ == "__main__":
    main()
