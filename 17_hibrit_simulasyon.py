r"""
Adım 17 (Tamamen Standartlaştırılmış, Sabitsiz ve Volatilite Frenli Simülasyon)
-------------------------------------------------------------------------------
Metodolojik İlkeler:
  1) Sinyaller .shift(1) ile 1 ay geciktirilir (Ay sonunda oluşan tahmin sinyali
     bir sonraki ayın satın alma kararında kullanılır).
  2) Volatilite Rejim Freni:
     - t ayındaki oynaklık yalnızca <= t-1 fiyatlarını kullanır (12 aylık pencere).
     - Referans medyan oynaklık t-1 ve öncesindeki 120 ayı kullanır.
  3) Kalibrasyon (2015-2019) hiçbir keyfi ceza sabiti kullanmadan doğrudan
     Beklenen Net Maliyet Minimasyonu (E[Cost]) ve Hizmet Düzeyi Kısıtına göre
     en iyi beta parametresini seçer.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path("data/envanter.db")
CIKTI = Path("data/hibrit_simulasyon_sonuc.csv")

SIM_BAS = "2015-01-01"
KALIB_SON = "2019-12-01"
TEST_BAS = "2020-01-01"
N_SENARYO = 200
SEED = 7

Z = 1.65
R = 1
ACIL_PRIM = 0.25
K_NAIF = 3

BETA_GRID = [0.0, 0.15, 0.25, 0.40, 0.55]
DUYARLILIK_GRID = [1.0, 1.5]

TAHMIN_MODELLERI = [
    "ar1_working", "mr_maliyet", "ridge_dis",
    "hibrit_ensemble", "quant_yon_hibrit", "haber_hibrit",
    "pls_makro", "kantil_asimetrik", "super_hibrit", "auto_pilot",
]
S_CARPANLARI = [1, 5, 10]


def veri_yukle():
    with sqlite3.connect(DB) as con:
        ham = pd.read_sql("SELECT * FROM hammadde", con).set_index("id")
        fiyat = pd.read_sql("SELECT * FROM fiyat", con, parse_dates=["tarih"]) \
            .pivot(index="tarih", columns="hammadde_id", values="fiyat_usd_ton")
        tuk = pd.read_sql("SELECT * FROM tuketim", con, parse_dates=["tarih"]) \
            .pivot(index="tarih", columns="hammadde_id", values="miktar_ton")
        tah1 = pd.read_sql(
            "SELECT tarih, hammadde_id, model, tahmin_log_degisim FROM tahmin WHERE ufuk=1",
            con, parse_dates=["tarih"]
        )
        tah3 = pd.read_sql(
            "SELECT tarih, hammadde_id, model, tahmin_log_degisim FROM tahmin WHERE ufuk=3",
            con, parse_dates=["tarih"]
        )
        tah6 = pd.read_sql(
            "SELECT tarih, hammadde_id, model, tahmin_log_degisim FROM tahmin WHERE ufuk=6",
            con, parse_dates=["tarih"]
        )

    aktif_idler = [h for h in ham.index if h in fiyat.columns and h in tuk.columns]
    ham = ham.loc[aktif_idler]
    fiyat = fiyat[aktif_idler].sort_index()
    tuk = tuk[aktif_idler].sort_index()

    # Tüm hammaddelerin ortak ve eksiksiz olduğu tarih kesişimini al (NaN bulaşmasını engeller)
    ortak_idx = tuk.loc[tuk.index >= SIM_BAS].dropna().index.intersection(fiyat.dropna().index)
    tuk = tuk.loc[ortak_idx]
    fiyat_sim = fiyat.loc[ortak_idx]
    return ham, fiyat, fiyat_sim, tuk, tah1, tah3, tah6


def talep_senaryolari(tuk: pd.Series, rng):
    ay_ort = tuk.groupby(tuk.index.month).mean()
    beklenen = tuk.index.month.map(ay_ort).values
    cv = float(np.nanstd(tuk.values / beklenen))
    if not np.isfinite(cv):
        cv = 0.12
    T = len(tuk)
    M = np.maximum(0.0, beklenen[:, None] * rng.normal(1, cv, size=(T, N_SENARYO)))
    M[:, 0] = tuk.values
    return M


def vol_rejim_freni_uret(fiyat_tum_seri: pd.Series, sim_idx: pd.DatetimeIndex) -> np.ndarray:
    """Sızıntısız Volatilite Rejim Çarpanı (12 aylık pencere, 120 aylık medyan referans)."""
    r1 = np.log(fiyat_tum_seri).diff(1)
    vol_12 = r1.rolling(12, min_periods=6).std()
    vol_med_120 = vol_12.shift(1).rolling(120, min_periods=36).median()

    v_now = vol_12.shift(1).reindex(sim_idx).ffill().fillna(0.04)
    v_ref = vol_med_120.shift(1).reindex(sim_idx).ffill().fillna(0.04)

    oran = (v_ref / v_now.clip(lower=1e-4)).clip(0.0, 1.0)
    fren = np.where(v_now <= v_ref, 1.0, np.clip(oran ** 2, 0.10, 1.0))
    return np.nan_to_num(fren, nan=1.0)


def bilesik_sinyal_uret(idx, hid, m, tah1, tah3, tah6, vol_fren):
    s1 = tah1[(tah1.hammadde_id == hid) & (tah1.model == m)].groupby("tarih")["tahmin_log_degisim"].last()
    s3 = tah3[(tah3.hammadde_id == hid) & (tah3.model == m)].groupby("tarih")["tahmin_log_degisim"].last()
    s6 = (
        tah6[(tah6.hammadde_id == hid) & (tah6.model == m)].groupby("tarih")["tahmin_log_degisim"].last()
        if not tah6.empty else pd.Series(dtype=float)
    )

    v1 = s1.shift(1).reindex(idx).fillna(0.0)
    v3 = s3.shift(1).reindex(idx).fillna(0.0)
    v6 = s6.shift(1).reindex(idx).fillna(0.0)

    if s6.notna().sum() > 24:
        ham_sinyal = 0.15 * v1 + 0.50 * (v3 / 3.0) + 0.35 * (v6 / 6.0)
    else:
        ham_sinyal = 0.25 * v1 + 0.75 * (v3 / 3.0)

    kayan_std = ham_sinyal.expanding(min_periods=12).std().replace(0, np.nan).ffill().fillna(0.02).clip(lower=0.005)
    z_ham = (ham_sinyal / kayan_std).clip(-3.0, 3.0).fillna(0.0).values
    return np.nan_to_num(z_ham * vol_fren, nan=0.0)


def simule_surekli(politika, P, talep, z_sinyal, par, beta_max=0.0, k_egim=1.0):
    T, N = talep.shape
    d, sig, L = par["d"], par["sigma"], par["L"]
    S_sip, h = par["S"], par["h"]
    D_yil = 12 * d
    rop = d * (L + R) + Z * sig * np.sqrt(L + R)

    stok = np.full(N, rop)
    kuyruk = [np.zeros(N) for _ in range(L)]
    V0 = stok * P[0]

    nakit = np.zeros((T, N))
    deger = np.zeros((T, N))
    kisit = np.zeros((T, N))
    siparis = np.zeros((T, N))
    stok_son = np.zeros((T, N))

    for t in range(T):
        stok = stok + kuyruk.pop(0)
        yolda = sum(kuyruk) if kuyruk else 0.0
        ip = stok + yolda

        if politika == "sabit_aralik":
            if t % K_NAIF == 0:
                hedef = (K_NAIF + L) * d + Z * sig * np.sqrt(K_NAIF + L)
                q = np.maximum(0.0, hedef - ip)
            else:
                q = np.zeros(N)
        else:
            Pbar = P[max(0, t - 11): t + 1].mean()
            Q = np.sqrt(2 * D_yil * S_sip / (h * Pbar))
            tetik, Qm = rop, Q

            if politika != "rop_eoq" and beta_max > 0.0:
                w = float(np.tanh(k_egim * z_sinyal[t]))
                tetik = rop + (beta_max * w) * d
                Qm = max(1e-3, Q * (1.0 + beta_max * w))

            n = np.maximum(1.0, np.ceil((tetik - ip) / Qm))
            q = np.where(ip <= tetik, n * Qm, 0.0)

        kuyruk.append(q)
        karsilanan = np.minimum(stok, talep[t])
        eksik = talep[t] - karsilanan
        stok = stok - karsilanan

        nakit[t] = (q * P[t] + S_sip * (q > 0)
                    + eksik * P[t] * (1 + ACIL_PRIM)
                    + h / 12 * P[t] * stok)
        deger[t] = (stok + (sum(kuyruk) if kuyruk else 0.0)) * P[t]
        kisit[t], siparis[t], stok_son[t] = eksik, q, stok

    return dict(nakit=nakit, deger=deger, V0=V0, eksik=kisit, siparis=siparis, stok=stok_son)


def net_maliyet(sim, a, b):
    v_bas = sim["V0"] if a == 0 else sim["deger"][a - 1]
    return sim["nakit"][a:b].sum(axis=0) - (sim["deger"][b - 1] - v_bas)


def degerlendir(veri, carpan, pencereler, idx):
    T = len(idx)

    def par_of(v):
        p = dict(v["par"])
        p["S"] *= carpan
        return p

    mevcut_modeller = [m for m in TAHMIN_MODELLERI if all(m in v["f"] for v in veri.values())]
    kaynaklar = mevcut_modeller + ["mukemmel"]

    secilen = {}
    a_kal, b_kal = pencereler["kalibrasyon"]
    for m in kaynaklar:
        secilen[m] = {}
        for hid, v in veri.items():
            sim_taban = simule_surekli("rop_eoq", v["P"], v["talep"], np.zeros(T), par_of(v))
            taban = net_maliyet(sim_taban, a_kal, b_kal)
            talep_kal = v["talep"][a_kal:b_kal].sum(axis=0).mean()
            hizmet_taban = 1.0 - sim_taban["eksik"][a_kal:b_kal].sum(axis=0).mean() / talep_kal

            en_iyi_skor = 0.0
            en_iyi_par = (0.0, 1.0)
            for b_max in BETA_GRID:
                if b_max == 0.0:
                    continue
                for k_val in DUYARLILIK_GRID:
                    sim_pol = simule_surekli(m, v["P"], v["talep"], v["f"][m], par_of(v), b_max, k_val)
                    pol = net_maliyet(sim_pol, a_kal, b_kal)
                    hizmet_pol = 1.0 - sim_pol["eksik"][a_kal:b_kal].sum(axis=0).mean() / talep_kal

                    if hizmet_pol < hizmet_taban - 0.005:
                        continue

                    fark_pct = 100 * (pol.mean() - taban.mean()) / taban.mean()
                    if fark_pct < en_iyi_skor - 1e-4:
                        en_iyi_skor = fark_pct
                        en_iyi_par = (b_max, k_val)
            secilen[m][hid] = en_iyi_par

    a_test, b_test = pencereler["test"]
    satirlar, kayit_sip, kayit_stok = [], [], []

    for hid, v in veri.items():
        sonuc = {
            "sabit_aralik": simule_surekli("sabit_aralik", v["P"], v["talep"], np.zeros(T), par_of(v)),
            "rop_eoq": simule_surekli("rop_eoq", v["P"], v["talep"], np.zeros(T), par_of(v)),
        }
        for m in kaynaklar:
            b_max, k_val = secilen[m][hid]
            sonuc[m] = simule_surekli(m, v["P"], v["talep"], v["f"][m], par_of(v), b_max, k_val)

        taban = net_maliyet(sonuc["rop_eoq"], a_test, b_test)
        talep_toplam = v["talep"][a_test:b_test].sum(axis=0)

        for ad, sim in sonuc.items():
            c = net_maliyet(sim, a_test, b_test)
            fark = 100 * (c - taban) / taban
            se = fark.std(ddof=1) / np.sqrt(N_SENARYO)
            tasarruf_usd = round(float(np.nanmean(taban - c)))
            b_sec, _ = secilen.get(ad, {}).get(hid, (0.0, 1.0)) if ad in kaynaklar else (0.0, 1.0)
            satirlar.append(dict(
                S_carpani=carpan,
                hammadde=hid,
                politika=ad,
                kalib_beta=b_sec,
                net_maliyet_usd=round(float(np.nanmean(c))),
                tasarruf_usd=tasarruf_usd,
                rop_eoq_e_gore_pct=round(float(np.nanmean(fark)), 2),
                ci95_alt=round(float(np.nanmean(fark) - 1.96 * se), 2),
                ci95_ust=round(float(np.nanmean(fark) + 1.96 * se), 2),
                hizmet_duzeyi=round(float(1 - sim["eksik"][a_test:b_test].sum(axis=0).mean() / talep_toplam.mean()), 4),
                yillik_siparis=round(float((sim["siparis"][a_test:b_test, :] > 0).sum(axis=0).mean() / ((b_test - a_test) / 12)), 1),
            ))
            for t in range(T):
                tarih = idx[t].strftime("%Y-%m-%d")
                kayit_stok.append((tarih, hid, ad, float(sim["stok"][t, 0])))
                if sim["siparis"][t, 0] > 0:
                    kayit_sip.append((tarih, hid, ad, float(sim["siparis"][t, 0]), float(v["P"][t])))

    return pd.DataFrame(satirlar), kayit_stok, kayit_sip


def main():
    if not DB.exists():
        raise FileNotFoundError("Önce 18, 22 ve 25 numaralı scriptleri çalıştır.")
    rng = np.random.default_rng(SEED)
    ham, fiyat_tum, fiyat, tuk, tah1, tah3, tah6 = veri_yukle()
    idx = tuk.index
    T = len(idx)
    k_son = int((idx <= KALIB_SON).sum())
    print(f"Simülasyon tarih aralığı: {idx[0]:%Y-%m-%d} -> {idx[-1]:%Y-%m-%d} (Kalibrasyon: {k_son} ay, Test: {T - k_son} ay)")
    pencereler = {"kalibrasyon": (0, k_son), "test": (k_son, T)}

    veri = {}
    for hid in ham.index:
        p = ham.loc[hid]
        par = dict(d=tuk[hid].mean(), sigma=tuk[hid].std(), L=int(p.tedarik_suresi_ay),
                   S=float(p.siparis_maliyeti), h=float(p.tutma_orani))
        vol_fren = vol_rejim_freni_uret(fiyat_tum[hid], idx)

        g1 = np.log(fiyat_tum[hid].shift(-1) / fiyat_tum[hid]).reindex(idx).fillna(0)
        g3 = np.log(fiyat_tum[hid].shift(-3) / fiyat_tum[hid]).reindex(idx).fillna(0)
        g_bilesik = 0.35 * g1 + 0.65 * (g3 / 3.0)
        std_g = float(g_bilesik.std())
        f = {"mukemmel": (g_bilesik / max(std_g, 1e-6)).clip(-3.0, 3.0).fillna(0.0).values}

        for m in TAHMIN_MODELLERI:
            if not tah1[(tah1.hammadde_id == hid) & (tah1.model == m)].empty:
                f[m] = bilesik_sinyal_uret(idx, hid, m, tah1, tah3, tah6, vol_fren)
        veri[hid] = dict(par=par, P=fiyat[hid].values, talep=talep_senaryolari(tuk[hid], rng), f=f)

    tum, dash = [], None
    for carpan in S_CARPANLARI:
        df, ks, kp = degerlendir(veri, carpan, pencereler, idx)
        tum.append(df)
        if carpan == 5:
            dash = (ks, kp)

    sonuc_df = pd.concat(tum, ignore_index=True)
    sonuc_df.to_csv(CIKTI, index=False)
    if dash is not None:
        with sqlite3.connect(DB) as con:
            pd.DataFrame(dash[0], columns=["tarih", "hammadde_id", "politika", "stok_ton"]) \
                .to_sql("sim_stok", con, if_exists="replace", index=False)
            pd.DataFrame(dash[1], columns=["tarih", "hammadde_id", "politika", "miktar_ton", "fiyat_usd_ton"]) \
                .to_sql("sim_siparis", con, if_exists="replace", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 120)
    print("\n=== STANDART KALİBRASYONLU VE VOLATİLİTE FRENLİ SİMÜLASYON SONUÇLARI ===")
    print(sonuc_df.to_string(index=False))
    print(f"\nKaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()