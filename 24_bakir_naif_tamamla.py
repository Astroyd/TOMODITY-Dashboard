import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB = Path("data/envanter.db")
TEST_BASLANGIC = "2012-01-01"

with sqlite3.connect(DB) as con:
    fiy = pd.read_sql("SELECT tarih, hammadde_id, fiyat_usd_ton FROM fiyat ORDER BY tarih", con, parse_dates=["tarih"])
    
    # Sadece bakir için eksik naif satırlarını temizleyip 1, 3, 6 ay için yeniden yaz
    con.execute("DELETE FROM tahmin WHERE hammadde_id = 'bakir' AND model = 'naif'")
    
    s = fiy[fiy["hammadde_id"] == "bakir"].set_index("tarih")["fiyat_usd_ton"].sort_index()
    lp = np.log(s)
    kayitlar = []

    for h in [1, 3, 6]:
        y = lp.shift(-h) - lp
        test_idx = s.index[s.index >= TEST_BASLANGIC]
        test_idx = test_idx[: len(test_idx) - h]
        pos = {d: i for i, d in enumerate(s.index)}

        for t in test_idx:
            i = pos[t]
            p0 = float(s.iloc[i])
            kayitlar.append(dict(
                tarih=t.strftime("%Y-%m-%d"),
                hedef_tarih=s.index[i + h].strftime("%Y-%m-%d"),
                hammadde_id="bakir",
                ufuk=h,
                model="naif",
                tahmin_log_degisim=0.0,
                tahmin_fiyat=p0,
                gercek_fiyat=float(s.iloc[i + h]),
                gercek_log_degisim=float(y.iloc[i]),
            ))

    pd.DataFrame(kayitlar).to_sql("tahmin", con, if_exists="append", index=False)

print(f"[OK] Bakır 1, 3 ve 6 ay için toplam {len(kayitlar)} 'naif' satırı veritabanına eklendi.")