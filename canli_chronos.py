r"""
TOMODITY — İleriye Dönük Olasılıksal Tahmin Motoru (Amazon Chronos-2 · P10–P90)
-------------------------------------------------------------------------------
AKADEMİK VE SIZINTISIZLIK KURALI:
  Chronos-2 ve Chronos-Bolt gibi Zaman Serisi Temel Modelleri (TSFM) 2024-2025'e
  kadar olan kamusal verilerle önceden eğitildiği (pretrained) için, 2020-2026
  tarihsel backtest tablosuna KESİNLİKLE karıştırılmaz. Bu modül YALNIZCA son
  gözlemlenen aydan sonraki +1..+6 ay için canlı ileri olasılık bandı (P10, P25,
  P50, P75, P90) üretir ve TOMODITY'nin sızıntısız uzman modeliyle yan yana sunar.

Kademeli Çalışma Mimarisi:
  1) Kademe 1 (Öncelikli): amazon/chronos-2  — Çok değişkenli + dış değişken (covariate)
     destekli sıfır-eğitim (zero-shot) temel model.
  2) Kademe 2 (Hızlı Yedek): amazon/chronos-bolt-small — Chronos-2 kurulu değilse
     veya belleğe sığmazsa doğrudan kantil üreten hafif temel model.
  3) Kademe 3 (Çevrimdışı Yedek): Konformal Kantil Bootstrap — 'chronos-forecasting'
     henüz kurulmadıysa bile uygulamanın çökmemesi için uzman modelin gerçek örneklem-dışı
     hatalarından kalibre edilmiş olasılık bandı üretir (motor sütununda açıkça belirtilir).

Kurulum (Chronos-2 için):
    & c:\python315\python.exe -m pip install "chronos-forecasting>=2.0" torch

Çalıştırmak için:
    & c:\python315\python.exe canli_chronos.py
"""

import sqlite3
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DB = Path("data/envanter.db")
DIS_CSV = Path("data/dis_degiskenler.csv")
HABER_CSV = Path("data/haber_endeksleri.csv")
CIKTI_CSV = Path("data/canli_chronos_tahmin.csv")

UFUK_AY = 6
KANTILLER = [0.10, 0.25, 0.50, 0.75, 0.90]
EMTIA_COVARIATE = {
    "kaucuk": ["petrol_brent", "dogalgaz_ab", "bakir", "aluminyum", "epu_haber_endeksi_z"],
    "aluminyum": ["dogalgaz_ab", "komur", "petrol_brent", "bakir", "epu_haber_endeksi_z"],
    "bakir": ["petrol_brent", "dogalgaz_ab", "komur", "aluminyum", "epu_haber_endeksi_z"],
}
UZMAN_MODEL = {
    "kaucuk": "haber_hibrit",
    "aluminyum": "pls_makro",
    "bakir": "pls_makro",
}


def verileri_hazirla():
    if not DB.exists():
        raise FileNotFoundError("data/envanter.db bulunamadı.")

    with sqlite3.connect(DB) as con:
        fiy = pd.read_sql(
            "SELECT tarih, hammadde_id, fiyat_usd_ton FROM fiyat ORDER BY tarih",
            con,
            parse_dates=["tarih"],
        )
        tah = pd.read_sql(
            "SELECT tarih, hammadde_id, ufuk, model, tahmin_log_degisim, gercek_log_degisim FROM tahmin",
            con,
            parse_dates=["tarih"],
        )

    dis = pd.read_csv(DIS_CSV, parse_dates=["tarih"], index_col="tarih") if DIS_CSV.exists() else pd.DataFrame()
    hab = pd.read_csv(HABER_CSV, parse_dates=["tarih"], index_col="tarih") if HABER_CSV.exists() else pd.DataFrame()
    return fiy, tah, dis, hab


def _cihaz_sec() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _monoton_duzelt(vals: list[float]) -> list[float]:
    arr = np.maximum(np.asarray(vals, dtype=float), 1.0)
    return list(np.maximum.accumulate(arr))


# ---------------------------------------------------------------------------
# KADEME 1: AMAZON CHRONOS-2 (ÇOK DEĞİŞKENLİ + DIŞ DEĞİŞKENLİ)
# ---------------------------------------------------------------------------

def _chronos2_calistir(fiy: pd.DataFrame, dis: pd.DataFrame, hab: pd.DataFrame) -> tuple[pd.DataFrame, str] | tuple[None, str]:
    try:
        from chronos import Chronos2Pipeline
    except Exception as e:
        return None, f"Chronos2Pipeline yok: {e}"

    cihaz = _cihaz_sec()
    print(f"[INFO] amazon/chronos-2 yükleniyor (cihaz: {cihaz})...")
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=cihaz)

    birlesik_dis = dis.join(hab, how="outer") if (not dis.empty and not hab.empty) else (dis if not dis.empty else hab)
    satirlar = []
    motor_ad = "Chronos-2 (Çok Değişkenli)"

    for hid, g in fiy.groupby("hammadde_id"):
        s = g.set_index("tarih")["fiyat_usd_ton"].sort_index().dropna()
        s = s.asfreq("MS").ffill()
        if len(s) < 36:
            continue

        son_tarih = s.index[-1]
        son_fiyat = float(s.iloc[-1])

        # Geçmiş dış değişkenleri (past-only covariates) log/z ölçeğinde hazırla
        ctx = pd.DataFrame({
            "item_id": hid,
            "timestamp": s.index,
            "target": np.log(s.values),
        })
        cov_cols = []
        if not birlesik_dis.empty:
            for col in EMTIA_COVARIATE.get(hid, []):
                if col in birlesik_dis.columns:
                    cs = birlesik_dis[col].reindex(s.index).ffill().bfill()
                    if cs.notna().all() and cs.std() > 1e-6:
                        if "epu" in col or "_z" in col:
                            ctx[col] = cs.values
                        else:
                            ctx[col] = np.log(cs.clip(lower=1e-3).values)
                        cov_cols.append(col)

        # Önce çok değişkenli predict_df dene; API uyuşmazsa tek değişkenli predict_df'ye düş
        pred_df = None
        try:
            pred_df = pipe.predict_df(
                ctx,
                prediction_length=UFUK_AY,
                quantile_levels=KANTILLER,
                id_column="item_id",
                timestamp_column="timestamp",
                target="target",
            )
            if not cov_cols:
                motor_ad = "Chronos-2 (Tek Değişkenli)"
        except Exception:
            motor_ad = "Chronos-2 (Tek Değişkenli)"
            pred_df = pipe.predict_df(
                ctx[["item_id", "timestamp", "target"]],
                prediction_length=UFUK_AY,
                quantile_levels=KANTILLER,
                id_column="item_id",
                timestamp_column="timestamp",
                target="target",
            )

        pred_df = pred_df.sort_values("timestamp").reset_index(drop=True)
        for h_idx, row in pred_df.iterrows():
            q_logs = []
            for q in KANTILLER:
                val = None
                for k_aday in (str(q), f"{q:.2f}", f"{q:.1f}", q):
                    if k_aday in pred_df.columns:
                        val = float(row[k_aday])
                        break
                if val is None:
                    val = float(row.get("predictions", np.log(son_fiyat)))
                q_logs.append(val)

            q_fiyat = _monoton_duzelt([np.exp(v) for v in q_logs])
            hedef_t = pd.Timestamp(row["timestamp"]) if "timestamp" in row else (son_tarih + pd.DateOffset(months=h_idx + 1))
            satirlar.append(_satir_olustur(hid, h_idx + 1, hedef_t, son_tarih, son_fiyat, q_fiyat, motor_ad))

    return (pd.DataFrame(satirlar), motor_ad) if satirlar else (None, "Chronos-2 boş sonuç döndürdü")


# ---------------------------------------------------------------------------
# KADEME 2: AMAZON CHRONOS-BOLT (HAFİF YEDEK)
# ---------------------------------------------------------------------------

def _chronos_bolt_calistir(fiy: pd.DataFrame) -> tuple[pd.DataFrame, str] | tuple[None, str]:
    try:
        import torch
        from chronos import BaseChronosPipeline
    except Exception as e:
        return None, f"BaseChronosPipeline yok: {e}"

    cihaz = _cihaz_sec()
    print(f"[INFO] amazon/chronos-bolt-small yükleniyor (cihaz: {cihaz})...")
    pipe = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-small",
        device_map=cihaz,
        torch_dtype=torch.float32,
    )

    satirlar = []
    motor_ad = "Chronos-Bolt-Small"
    for hid, g in fiy.groupby("hammadde_id"):
        s = g.set_index("tarih")["fiyat_usd_ton"].sort_index().dropna().asfreq("MS").ffill()
        if len(s) < 36:
            continue
        son_tarih = s.index[-1]
        son_fiyat = float(s.iloc[-1])

        context = torch.tensor(np.log(s.values), dtype=torch.float32)
        quantiles, _ = pipe.predict_quantiles(
            context=context,
            prediction_length=UFUK_AY,
            quantile_levels=KANTILLER,
        )
        q_arr = quantiles[0].detach().cpu().numpy()

        for h_idx in range(UFUK_AY):
            q_fiyat = _monoton_duzelt([np.exp(float(v)) for v in q_arr[h_idx]])
            hedef_t = son_tarih + pd.DateOffset(months=h_idx + 1)
            satirlar.append(_satir_olustur(hid, h_idx + 1, hedef_t, son_tarih, son_fiyat, q_fiyat, motor_ad))

    return (pd.DataFrame(satirlar), motor_ad) if satirlar else (None, "Chronos-Bolt boş sonuç döndürdü")


# ---------------------------------------------------------------------------
# KADEME 3: KONFORMAL KANTİL BOOTSTRAP (ÇEVRİMDIŞI YEDEK)
# ---------------------------------------------------------------------------

def _konformal_yedek_calistir(fiy: pd.DataFrame, tah: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    chronos-forecasting kurulu değilse, mevcut sızıntısız uzman modelin gerçek
    örneklem-dışı artık dağılımından (empirical conformal residuals) 1..6 ay
    olasılık bandı üretir.
    """
    satirlar = []
    motor_ad = "Konformal-Yedek (Uzman Artıkları)"

    for hid, g in fiy.groupby("hammadde_id"):
        s = g.set_index("tarih")["fiyat_usd_ton"].sort_index().dropna().asfreq("MS").ffill()
        if len(s) < 36:
            continue
        son_tarih = s.index[-1]
        son_fiyat = float(s.iloc[-1])
        r1 = np.log(s).diff().dropna()
        vol_1m = float(r1.tail(36).std())

        uzman = UZMAN_MODEL.get(hid, "haber_hibrit")
        t_u = tah[(tah["hammadde_id"] == hid) & (tah["model"] == uzman)]

        noktalar = {0: 0.0}
        artiklar = {}
        for h in (1, 3, 6):
            sub = t_u[t_u["ufuk"] == h].sort_values("tarih")
            if not sub.empty:
                noktalar[h] = float(sub.iloc[-1]["tahmin_log_degisim"])
                err = (sub["gercek_log_degisim"] - sub["tahmin_log_degisim"]).dropna().tail(60).values
                if len(err) >= 12:
                    artiklar[h] = err

        xs = sorted(noktalar.keys())
        ys = [noktalar[k] for k in xs]

        for h in range(1, UFUK_AY + 1):
            merkez_log = float(np.interp(h, xs, ys))
            if h in artiklar:
                q_err = np.quantile(artiklar[h], KANTILLER)
            else:
                ref_h = min(artiklar.keys(), key=lambda k: abs(k - h)) if artiklar else None
                if ref_h is not None:
                    q_err = np.quantile(artiklar[ref_h], KANTILLER) * np.sqrt(h / ref_h)
                else:
                    z_vals = np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816])
                    q_err = z_vals * vol_1m * np.sqrt(h)

            q_fiyat = _monoton_duzelt([son_fiyat * np.exp(merkez_log + float(e)) for e in q_err])
            hedef_t = son_tarih + pd.DateOffset(months=h)
            satirlar.append(_satir_olustur(hid, h, hedef_t, son_tarih, son_fiyat, q_fiyat, motor_ad))

    return pd.DataFrame(satirlar), motor_ad


def _satir_olustur(hid, h, hedef_t, son_tarih, son_fiyat, q_fiyat, motor_ad) -> dict:
    p10, p25, p50, p75, p90 = [round(float(v), 2) for v in q_fiyat]
    deg_pct = round((p50 / son_fiyat - 1.0) * 100.0, 2) if son_fiyat > 0 else 0.0
    bant_pct = round((p90 - p10) / max(p50, 1e-6) * 100.0, 1)
    return dict(
        hammadde_id=str(hid),
        ufuk_ay=int(h),
        hedef_tarih=pd.Timestamp(hedef_t).strftime("%Y-%m-%d"),
        son_spot_tarih=pd.Timestamp(son_tarih).strftime("%Y-%m-%d"),
        son_spot_fiyat=round(float(son_fiyat), 2),
        p10=p10,
        p25=p25,
        p50=p50,
        p75=p75,
        p90=p90,
        p50_degisim_pct=deg_pct,
        bant_genisligi_pct=bant_pct,
        motor=motor_ad,
        guncelleme_tarihi=datetime.now().strftime("%Y-%m-%d %H:%M"),
    )


def guncelle(sessiz: bool = False) -> pd.DataFrame:
    fiy, tah, dis, hab = verileri_hazirla()

    df_out = None
    motor = ""

    # Kademe 1: Amazon Chronos-2
    try:
        df_c2, msg_c2 = _chronos2_calistir(fiy, dis, hab)
        if df_c2 is not None and not df_c2.empty:
            df_out, motor = df_c2, msg_c2
        elif not sessiz:
            print(f"[BİLGİ] Chronos-2 atlandı ({msg_c2}), Chronos-Bolt deneniyor...")
    except Exception as e:
        if not sessiz:
            print(f"[BİLGİ] Chronos-2 çalıştırılamadı ({e}), Chronos-Bolt deneniyor...")

    # Kademe 2: Amazon Chronos-Bolt
    if df_out is None:
        try:
            df_cb, msg_cb = _chronos_bolt_calistir(fiy)
            if df_cb is not None and not df_cb.empty:
                df_out, motor = df_cb, msg_cb
            elif not sessiz:
                print(f"[BİLGİ] Chronos-Bolt atlandı ({msg_cb}), Konformal-Yedek kullanılıyor...")
        except Exception as e:
            if not sessiz:
                print(f"[BİLGİ] Chronos-Bolt çalıştırılamadı ({e}), Konformal-Yedek kullanılıyor...")

    # Kademe 3: Çevrimdışı Konformal Yedek
    if df_out is None:
        df_out, motor = _konformal_yedek_calistir(fiy, tah)

    CIKTI_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(CIKTI_CSV, index=False)

    if not sessiz:
        print(f"[OK] Aktif motor: {motor} | Kaydedildi: {CIKTI_CSV} ({len(df_out)} satır)")
        pd.set_option("display.width", 220)
        print("\n=== İLERİ OLASILIKSAL TAHMİN ÖZETİ (1A / 3A / 6A) ===")
        oz = df_out[df_out["ufuk_ay"].isin([1, 3, 6])][
            ["hammadde_id", "ufuk_ay", "hedef_tarih", "son_spot_fiyat", "p10", "p50", "p90", "p50_degisim_pct", "bant_genisligi_pct", "motor"]
        ]
        print(oz.to_string(index=False))

    return df_out


if __name__ == "__main__":
    guncelle(sessiz=False)
