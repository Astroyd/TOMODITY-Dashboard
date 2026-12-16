"""
TOMODITY — Canlı Günlük Vadeli Piyasa, Vadeli Eğri (Basis) & Ay-İçi Nowcasting Motoru
-------------------------------------------------------------------------------------
World Bank Pink Sheet aylık ortalama verisindeki 1 aylık gecikmeyi (Working, 1960)
canlı günlük borsa vadeli kapanışlarıyla kırar ve Kaldor–Working–Brennan depolama
teorisine göre vadeli işlem eğrisini (Backwardation / Contango) ölçer.

Çıktılar (data/ klasörüne kaydedilir):
  - data/canli_vadeli_ozet.csv : Emtia ve makro referans başına canlı özet + basis + nowcast
  - data/canli_vadeli_seri.csv : Son 120 iş günü günlük kapanış serileri (USD/ton veya yerel birim)
  - data/canli_vadeli_egri.csv : Yakın ve uzak vadeli kontrat eğrisi (Term Structure)

Not:
  - Doğal Kauçuk (RSS3/TSR20) için ücretsiz canlı Yahoo Finance vadeli akışı bulunmadığından,
    maliyet sepetindeki ana girdi Brent Petrol (BZ=F) ve ana ihracatçı para birimi Tayland
    Bahtı (THB=X) üzerinden şeffaf biçimde "Maliyet & İkame Vekili" nowcast üretilir.
  - Doğrudan harici paket (yfinance) gerektirmeden Yahoo Finance public chart API kullanır;
    ağ hatası durumunda mevcut kayıtlı CSV dosyalarını korur.

Çalıştırmak için:
    & c:\python315\python.exe canli_vadeli.py
"""

import json
import sqlite3
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path("data/envanter.db")
OZET_CSV = Path("data/canli_vadeli_ozet.csv")
SERI_CSV = Path("data/canli_vadeli_seri.csv")
EGRI_CSV = Path("data/canli_vadeli_egri.csv")

AY_KODLARI = {
    1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M",
    7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z",
}
AY_ADLARI_TR = {
    1: "Oca", 2: "Şub", 3: "Mar", 4: "Nis", 5: "May", 6: "Haz",
    7: "Tem", 8: "Ağu", 9: "Eyl", 10: "Eki", 11: "Kas", 12: "Ara",
}

LB_TO_TON = 2204.62262


# ---------------------------------------------------------------------------
# 1. YAHOO FINANCE GÜNLÜK VERİ ÇEKİCİ (HARİCİ PAKETSİZ + YF YEDEKLİ)
# ---------------------------------------------------------------------------

def yahoo_gunluk_cek(sembol: str, aralik: str = "6mo", timeout: int = 12) -> pd.Series:
    """Belirtilen sembol için günlük kapanış serisi döndürür (index: pd.DatetimeIndex)."""
    enc = urllib.parse.quote(sembol, safe="")
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{enc}?range={aralik}&interval=1d&includePrePost=false"
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            res = payload.get("chart", {}).get("result")
            if not res:
                continue
            r0 = res[0]
            ts = r0.get("timestamp") or []
            closes = r0.get("indicators", {}).get("quote", [{}])[0].get("close") or []
            if not ts or not closes:
                continue
            dt = pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize()
            s = pd.Series(closes, index=dt, dtype=float).dropna()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) >= 2:
                return s
        except Exception:
            continue

    # Yedek: yfinance kuruluysa onu dene
    try:
        import yfinance as yf
        df = yf.download(sembol, period=aralik, interval="1d", progress=False, auto_adjust=False)
        if df is not None and not df.empty and "Close" in df.columns:
            c = df["Close"]
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
            c = pd.to_numeric(c, errors="coerce").dropna().sort_index()
            if len(c) >= 2:
                return c
    except Exception:
        pass

    return pd.Series(dtype=float)


def bakir_tona_cevir(seri: pd.Series) -> pd.Series:
    """COMEX HG=F fiyatını (USD/lb veya sent/lb) güvenle USD/metrik ton'a çevirir."""
    if seri.empty:
        return seri
    med = float(seri.median())
    if med > 50.0:
        # Sent/lb kotasyonu (ör. 450 sent/lb -> $9,920/ton)
        return seri * (LB_TO_TON / 100.0)
    return seri * LB_TO_TON


def son_wb_fiyatlari_oku() -> dict[str, tuple[float, str]]:
    """data/envanter.db içindeki son World Bank aylık spot fiyatlarını okur."""
    if not DB.exists():
        return {}
    out = {}
    with sqlite3.connect(DB) as con:
        df = pd.read_sql(
            "SELECT hammadde_id, tarih, fiyat_usd_ton FROM fiyat ORDER BY tarih",
            con,
            parse_dates=["tarih"],
        )
    for hid, g in df.groupby("hammadde_id"):
        son = g.dropna(subset=["fiyat_usd_ton"]).iloc[-1]
        out[str(hid)] = (float(son["fiyat_usd_ton"]), pd.Timestamp(son["tarih"]).strftime("%Y-%m-%d"))
    return out


# ---------------------------------------------------------------------------
# 2. VADELİ İŞLEM EĞRİSİ (TERM STRUCTURE) & BASIS HESAPLAMA
# ---------------------------------------------------------------------------

def gelecek_kontrat_adaylari(kok: str, borsa: str, aktif_aylar: list[int], bugun: datetime, max_ay: int = 14) -> list[dict]:
    """Bugünden itibaren +1 .. +max_ay aralığındaki vadeli kontrat sembollerini dinamik üretir."""
    adaylar = []
    for offset in range(1, max_ay + 1):
        toplam_ay = (bugun.year * 12 + (bugun.month - 1)) + offset
        yil = toplam_ay // 12
        ay = (toplam_ay % 12) + 1
        if ay not in aktif_aylar:
            continue
        kod = AY_KODLARI[ay]
        yy = str(yil)[-2:]
        adaylar.append(dict(
            sembol=f"{kok}{kod}{yy}.{borsa}",
            vade_ay_uzaklik=offset,
            vade_etiket=f"{AY_ADLARI_TR[ay]} {yil}",
            vade_tarih=f"{yil:04d}-{ay:02d}-01",
        ))
    return adaylar


def vadeli_egri_cek(
    hid: str,
    kok: str,
    borsa: str,
    aktif_aylar: list[int],
    bugun: datetime,
    birim_cevir=None,
    birim_etiket: str = "USD/ton",
    max_nokta: int = 5,
) -> pd.DataFrame:
    """Aktif yakın ve uzak vade kontratlarının son kapanışlarını çeker."""
    adaylar = gelecek_kontrat_adaylari(kok, borsa, aktif_aylar, bugun, max_ay=15)
    satirlar = []
    for ad in adaylar:
        if len(satirlar) >= max_nokta:
            break
        s = yahoo_gunluk_cek(ad["sembol"], aralik="1mo", timeout=8)
        if s.empty:
            continue
        if birim_cevir is not None:
            s = birim_cevir(s)
        fiyat = float(s.iloc[-1])
        if not np.isfinite(fiyat) or fiyat <= 0:
            continue
        satirlar.append(dict(
            hammadde_id=hid,
            sembol=ad["sembol"],
            vade_ay_uzaklik=int(ad["vade_ay_uzaklik"]),
            vade_etiket=ad["vade_etiket"],
            vade_tarih=ad["vade_tarih"],
            fiyat=round(fiyat, 2),
            birim=birim_etiket,
            son_islem_tarihi=s.index[-1].strftime("%Y-%m-%d"),
        ))
    return pd.DataFrame(satirlar)


def basis_hesapla(egri_df: pd.DataFrame, on_vade_fiyat: float | None = None, on_vade_sembol: str = "") -> dict:
    """
    Yakın vade ile ~3-6 ay uzaklıktaki vade arasında Kaldor–Working–Brennan
    Basis (%) ve yıllıklandırılmış Roll Getirisi (%) hesaplar.
    """
    bos = dict(
        yakin_vade_sembol=on_vade_sembol,
        yakin_vade_fiyat=round(on_vade_fiyat, 2) if on_vade_fiyat else np.nan,
        uzak_vade_sembol="",
        uzak_vade_fiyat=np.nan,
        vade_farki_ay=0,
        basis_pct=np.nan,
        yillik_roll_getiri_pct=np.nan,
        egri_rejimi="Eğri Verisi Yok",
    )
    if egri_df.empty:
        return bos

    df = egri_df.sort_values("vade_ay_uzaklik").reset_index(drop=True)
    if len(df) < 2:
        return bos

    yakin = df.iloc[0]
    # 3 ila 6 ay daha uzak kontratı öncelikle seç; yoksa en uzak geçerli kontratı al
    farklar = df["vade_ay_uzaklik"] - yakin["vade_ay_uzaklik"]
    uygun = df[farklar >= 2]
    if uygun.empty:
        uzak = df.iloc[-1]
    else:
        hedef_idx = (uygun["vade_ay_uzaklik"] - (yakin["vade_ay_uzaklik"] + 4)).abs().idxmin()
        uzak = df.loc[hedef_idx]

    dm = int(uzak["vade_ay_uzaklik"] - yakin["vade_ay_uzaklik"])
    if dm <= 0 or float(uzak["fiyat"]) <= 0:
        return bos

    f_yakin = float(yakin["fiyat"])
    f_uzak = float(uzak["fiyat"])
    basis_pct = (f_yakin - f_uzak) / f_uzak * 100.0
    yillik_roll = basis_pct * (12.0 / dm)

    if yillik_roll >= 1.5:
        rejim = "Backwardation (Kıtlık)"
    elif yillik_roll <= -1.5:
        rejim = "Contango (Normal Stok)"
    else:
        rejim = "Yatay Eğri (Dengeli)"

    return dict(
        yakin_vade_sembol=str(yakin["sembol"]),
        yakin_vade_fiyat=round(f_yakin, 2),
        uzak_vade_sembol=str(uzak["sembol"]),
        uzak_vade_fiyat=round(f_uzak, 2),
        vade_farki_ay=dm,
        basis_pct=round(basis_pct, 2),
        yillik_roll_getiri_pct=round(yillik_roll, 2),
        egri_rejimi=rejim,
    )


# ---------------------------------------------------------------------------
# 3. CANLI ÖZET & AY-İÇİ NOWCAST MOTORU
# ---------------------------------------------------------------------------

def seri_istatistikleri(s: pd.Series) -> dict:
    son = float(s.iloc[-1])
    d1 = float((s.iloc[-1] / s.iloc[-2] - 1.0) * 100.0) if len(s) >= 2 else 0.0
    d5 = float((s.iloc[-1] / s.iloc[-6] - 1.0) * 100.0) if len(s) >= 6 else d1
    d21 = float((s.iloc[-1] / s.iloc[-22] - 1.0) * 100.0) if len(s) >= 22 else d5
    r_gun = np.log(s).diff().dropna()
    vol_21 = float(r_gun.tail(21).std() * np.sqrt(252) * 100.0) if len(r_gun) >= 10 else 20.0
    return dict(
        son_fiyat=round(son, 2),
        son_islem_tarihi=s.index[-1].strftime("%Y-%m-%d"),
        gunluk_degisim_pct=round(d1, 2),
        haftalik_5g_pct=round(d5, 2),
        aylik_21g_pct=round(d21, 2),
        gerceklesen_vol_21g_yillik=round(vol_21, 1),
    )


def nowcast_z_hesapla(ay_ici_fark_pct: float, vol_yillik_pct: float, yillik_roll_pct: float) -> float:
    """Ay-içi fiyat sapması (Working gecikmesi) + vadeli eğri baskısını [-2.5, +2.5] z-skoruna çevirir."""
    aylik_vol_pct = max(vol_yillik_pct / np.sqrt(12.0), 3.0)
    mtd_z = float(np.clip(ay_ici_fark_pct / aylik_vol_pct, -2.5, 2.5))
    if pd.notna(yillik_roll_pct):
        basis_z = float(np.clip(yillik_roll_pct / 8.0, -2.0, 2.0))
        return round(float(np.clip(0.65 * mtd_z + 0.35 * basis_z, -2.5, 2.5)), 2)
    return round(mtd_z, 2)


def guncelle(sessiz: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Tüm canlı vadeli fiyatları, vadeli eğrileri ve ay-içi nowcast sinyallerini çeker,
    data/canli_vadeli_*.csv dosyalarına kaydeder ve DataFrame üçlüsünü döndürür.
    """
    bugun = datetime.now()
    guncelleme_ts = bugun.strftime("%Y-%m-%d %H:%M")
    wb_son = son_wb_fiyatlari_oku()

    ozet_satirlar = []
    seri_parcalar = []
    egri_parcalar = []

    # 1) Önce ortak makro & enerji serilerini çek (Brent, DXY, THB)
    s_brent = yahoo_gunluk_cek("BZ=F", aralik="6mo")
    s_dxy = yahoo_gunluk_cek("DX-Y.NYB", aralik="6mo")
    s_thb = yahoo_gunluk_cek("THB=X", aralik="6mo")

    # 2) BAKIR (Doğrudan COMEX Vadeli: HG=F -> USD/ton + COMEX Eğrisi)
    s_cu_raw = yahoo_gunluk_cek("HG=F", aralik="6mo")
    if not s_cu_raw.empty:
        s_cu = bakir_tona_cevir(s_cu_raw)
        st_cu = seri_istatistikleri(s_cu)
        wb_cu, wb_cu_t = wb_son.get("bakir", (st_cu["son_fiyat"], ""))
        ay_ici_cu = (st_cu["son_fiyat"] / wb_cu - 1.0) * 100.0 if wb_cu > 0 else 0.0

        egri_cu = vadeli_egri_cek(
            "bakir", "HG", "CMX", [3, 5, 7, 9, 12], bugun,
            birim_cevir=bakir_tona_cevir, birim_etiket="USD/ton", max_nokta=5,
        )
        bas_cu = basis_hesapla(egri_cu, st_cu["son_fiyat"], "HG=F")
        if not egri_cu.empty:
            egri_parcalar.append(egri_cu)

        z_cu = nowcast_z_hesapla(ay_ici_cu, st_cu["gerceklesen_vol_21g_yillik"], bas_cu["yillik_roll_getiri_pct"])
        ozet_satirlar.append(dict(
            hammadde_id="bakir",
            ad="Bakır",
            guncelleme_tarihi=guncelleme_ts,
            kaynak_sembol="HG=F (COMEX)",
            veri_turu="Doğrudan Vadeli",
            birim="USD/ton",
            canli_fiyat=st_cu["son_fiyat"],
            son_wb_aylik=round(wb_cu, 2),
            son_wb_tarih=wb_cu_t,
            ay_ici_fark_pct=round(ay_ici_cu, 2),
            nowcast_sinyal_z=z_cu,
            **{k: v for k, v in st_cu.items() if k != "son_fiyat"},
            **bas_cu,
        ))
        seri_parcalar.append(pd.DataFrame({
            "tarih": s_cu.tail(120).index.strftime("%Y-%m-%d"),
            "hammadde_id": "bakir",
            "sembol": "HG=F",
            "fiyat": s_cu.tail(120).round(2).values,
            "birim": "USD/ton",
        }))
        if not sessiz:
            print(f"[OK] bakir (HG=F): ${st_cu['son_fiyat']:,.1f}/T | Ay-içi: {ay_ici_cu:+.2f}% | Eğri: {bas_cu['egri_rejimi']} ({bas_cu['yillik_roll_getiri_pct']}%)")

    # 3) ALÜMİNYUM (Doğrudan COMEX Vadeli: ALI=F -> USD/ton + COMEX Eğrisi)
    s_al = yahoo_gunluk_cek("ALI=F", aralik="6mo")
    if not s_al.empty:
        st_al = seri_istatistikleri(s_al)
        wb_al, wb_al_t = wb_son.get("aluminyum", (st_al["son_fiyat"], ""))
        ay_ici_al = (st_al["son_fiyat"] / wb_al - 1.0) * 100.0 if wb_al > 0 else 0.0

        egri_al = vadeli_egri_cek(
            "aluminyum", "ALI", "CMX", list(range(1, 13)), bugun,
            birim_cevir=None, birim_etiket="USD/ton", max_nokta=5,
        )
        bas_al = basis_hesapla(egri_al, st_al["son_fiyat"], "ALI=F")
        if not egri_al.empty:
            egri_parcalar.append(egri_al)

        z_al = nowcast_z_hesapla(ay_ici_al, st_al["gerceklesen_vol_21g_yillik"], bas_al["yillik_roll_getiri_pct"])
        ozet_satirlar.append(dict(
            hammadde_id="aluminyum",
            ad="Alüminyum",
            guncelleme_tarihi=guncelleme_ts,
            kaynak_sembol="ALI=F (COMEX)",
            veri_turu="Doğrudan Vadeli",
            birim="USD/ton",
            canli_fiyat=st_al["son_fiyat"],
            son_wb_aylik=round(wb_al, 2),
            son_wb_tarih=wb_al_t,
            ay_ici_fark_pct=round(ay_ici_al, 2),
            nowcast_sinyal_z=z_al,
            **{k: v for k, v in st_al.items() if k != "son_fiyat"},
            **bas_al,
        ))
        seri_parcalar.append(pd.DataFrame({
            "tarih": s_al.tail(120).index.strftime("%Y-%m-%d"),
            "hammadde_id": "aluminyum",
            "sembol": "ALI=F",
            "fiyat": s_al.tail(120).round(2).values,
            "birim": "USD/ton",
        }))
        if not sessiz:
            print(f"[OK] aluminyum (ALI=F): ${st_al['son_fiyat']:,.1f}/T | Ay-içi: {ay_ici_al:+.2f}% | Eğri: {bas_al['egri_rejimi']} ({bas_al['yillik_roll_getiri_pct']}%)")

    # 4) DOĞAL KAUÇUK (Şeffaf Maliyet & İkame Vekili: Brent Petrol BZ=F + Tayland Bahtı THB=X)
    if not s_brent.empty:
        st_bz = seri_istatistikleri(s_brent)
        wb_ru, wb_ru_t = wb_son.get("kaucuk", (2000.0, ""))

        # Sentetik kauçuk (bütadien) ham petrol türevi + Tayland RSS3 ihracat kuru geçişkenliği
        r_bz_21 = float(np.log(s_brent.iloc[-1] / s_brent.iloc[-22])) if len(s_brent) >= 22 else 0.0
        r_thb_21 = float(np.log(s_thb.iloc[-1] / s_thb.iloc[-22])) if len(s_thb) >= 22 else 0.0
        # THB güçlenirse (USD/THB düşerse -> -r_thb > 0) Tayland USD kauçuk fiyatı yukarı baskılanır
        baski_log = 0.35 * r_bz_21 + 0.25 * (-r_thb_21)
        nowcast_ru = wb_ru * float(np.exp(np.clip(baski_log, -0.15, 0.15)))
        ay_ici_ru = (nowcast_ru / wb_ru - 1.0) * 100.0 if wb_ru > 0 else 0.0

        # Enerji/Sentetik ikame vadeli eğrisi (Brent BZ veya WTI CL)
        egri_ru = vadeli_egri_cek(
            "kaucuk", "BZ", "NYM", [1, 3, 5, 7, 9, 11, 12], bugun,
            birim_cevir=None, birim_etiket="USD/varil (Brent Vekil)", max_nokta=5,
        )
        if len(egri_ru) < 2:
            egri_ru = vadeli_egri_cek(
                "kaucuk", "CL", "NYM", [1, 3, 5, 7, 9, 11, 12], bugun,
                birim_cevir=None, birim_etiket="USD/varil (WTI Vekil)", max_nokta=5,
            )
        bas_ru = basis_hesapla(egri_ru, st_bz["son_fiyat"], "BZ=F")
        if bas_ru["egri_rejimi"] != "Eğri Verisi Yok":
            bas_ru["egri_rejimi"] = f"Enerji Vekili · {bas_ru['egri_rejimi']}"
        if not egri_ru.empty:
            egri_parcalar.append(egri_ru)

        # Kauçuk günlük vekil serisi (son WB tabanına endekslenmiş maliyet-kur nowcast yörüngesi)
        s_bz_tail = s_brent.tail(120)
        brent_rel = np.log(s_bz_tail / s_bz_tail.iloc[-22]) if len(s_bz_tail) >= 22 else np.log(s_bz_tail / s_bz_tail.iloc[0])
        if not s_thb.empty:
            s_thb_al = s_thb.reindex(s_bz_tail.index).ffill().bfill()
            thb_rel = np.log(s_thb_al / s_thb_al.iloc[-22]) if len(s_thb_al) >= 22 else np.log(s_thb_al / s_thb_al.iloc[0])
        else:
            thb_rel = pd.Series(0.0, index=s_bz_tail.index)
        s_ru_proxy = wb_ru * np.exp((0.35 * brent_rel - 0.25 * thb_rel).clip(-0.25, 0.25))
        st_ru = seri_istatistikleri(s_ru_proxy)

        z_ru = nowcast_z_hesapla(ay_ici_ru, max(st_ru["gerceklesen_vol_21g_yillik"], 14.0), bas_ru["yillik_roll_getiri_pct"])
        ozet_satirlar.append(dict(
            hammadde_id="kaucuk",
            ad="Doğal Kauçuk",
            guncelleme_tarihi=guncelleme_ts,
            kaynak_sembol="BZ=F + THB=X (Vekil)",
            veri_turu="Maliyet & İkame Vekili",
            birim="USD/ton (Nowcast)",
            canli_fiyat=round(nowcast_ru, 2),
            son_wb_aylik=round(wb_ru, 2),
            son_wb_tarih=wb_ru_t,
            ay_ici_fark_pct=round(ay_ici_ru, 2),
            nowcast_sinyal_z=z_ru,
            **{k: v for k, v in st_ru.items() if k != "son_fiyat"},
            **bas_ru,
        ))
        seri_parcalar.append(pd.DataFrame({
            "tarih": s_ru_proxy.index.strftime("%Y-%m-%d"),
            "hammadde_id": "kaucuk",
            "sembol": "BZ=F+THB=X",
            "fiyat": s_ru_proxy.round(2).values,
            "birim": "USD/ton (Nowcast)",
        }))
        if not sessiz:
            print(f"[OK] kaucuk (Vekil BZ+THB): ${nowcast_ru:,.1f}/T | Ay-içi: {ay_ici_ru:+.2f}% | Eğri: {bas_ru['egri_rejimi']}")

    # 5) MAKRO REFERANSLAR (Brent Petrol ve Dolar Endeksi DXY)
    for mid, mad, sym, s_m, birim in [
        ("petrol_brent", "Brent Petrol", "BZ=F", s_brent, "USD/varil"),
        ("dxy", "Dolar Endeksi (DXY)", "DX-Y.NYB", s_dxy, "Endeks"),
    ]:
        if s_m.empty:
            continue
        st_m = seri_istatistikleri(s_m)
        ozet_satirlar.append(dict(
            hammadde_id=mid,
            ad=mad,
            guncelleme_tarihi=guncelleme_ts,
            kaynak_sembol=sym,
            veri_turu="Makro Referans",
            birim=birim,
            canli_fiyat=st_m["son_fiyat"],
            son_wb_aylik=np.nan,
            son_wb_tarih="",
            ay_ici_fark_pct=st_m["aylik_21g_pct"],
            nowcast_sinyal_z=0.0,
            **{k: v for k, v in st_m.items() if k != "son_fiyat"},
            yakin_vade_sembol=sym,
            yakin_vade_fiyat=st_m["son_fiyat"],
            uzak_vade_sembol="",
            uzak_vade_fiyat=np.nan,
            vade_farki_ay=0,
            basis_pct=np.nan,
            yillik_roll_getiri_pct=np.nan,
            egri_rejimi="Referans",
        ))

    df_ozet = pd.DataFrame(ozet_satirlar)
    df_seri = pd.concat(seri_parcalar, ignore_index=True) if seri_parcalar else pd.DataFrame()
    df_egri = pd.concat(egri_parcalar, ignore_index=True) if egri_parcalar else pd.DataFrame()

    # Yalnızca geçerli veri geldiyse üzerine yaz (ağ kesintisinde eski veriyi koru)
    OZET_CSV.parent.mkdir(parents=True, exist_ok=True)
    if not df_ozet.empty:
        df_ozet.to_csv(OZET_CSV, index=False)
    if not df_seri.empty:
        df_seri.to_csv(SERI_CSV, index=False)
    if not df_egri.empty:
        df_egri.to_csv(EGRI_CSV, index=False)

    if not sessiz:
        print(f"[OK] Kaydedildi: {OZET_CSV} ({len(df_ozet)} satır), {SERI_CSV} ({len(df_seri)} satır), {EGRI_CSV} ({len(df_egri)} satır)")

    return df_ozet, df_seri, df_egri


if __name__ == "__main__":
    oz, _, _ = guncelle(sessiz=False)
    if not oz.empty:
        pd.set_option("display.width", 220)
        cols = [
            "hammadde_id", "veri_turu", "canli_fiyat", "son_wb_aylik",
            "ay_ici_fark_pct", "gunluk_degisim_pct", "yillik_roll_getiri_pct",
            "egri_rejimi", "nowcast_sinyal_z",
        ]
        print("\n=== CANLI VADELİ & NOWCAST ÖZETİ ===")
        print(oz[[c for c in cols if c in oz.columns]].to_string(index=False))
