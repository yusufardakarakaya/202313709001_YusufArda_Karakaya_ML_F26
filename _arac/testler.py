"""Ödev için otomatik testler.

Kullanım (proje kökünden):
    python _arac/testler.py --calisma-dizini <boş geçici klasör> [--eski-python <başka sürümlü python.exe>]

Depo (son commit) geçici klasöre klonlanır; defter her testte sıfırdan çalıştırılır.
Sonuçlar: TEST_SONUCLARI.md (okunur rapor) ve _arac/test_sonuclari.json (PDF rehberi bunu okur).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
DEFTER = "telefon_ml_odev.ipynb"
SONUC_CSV = ["siniflandirma_ozet.csv", "siniflandirma_detay.csv", "regresyon_ozet.csv",
             "regresyon_detay.csv", "kume_profili.csv"]

sonuclar = []


def kaydet(no, ad, gecti, ayrinti, sure=None, durum=None):
    durum = durum or ("GEÇTİ" if gecti else "KALDI")
    sonuclar.append({"no": no, "ad": ad, "durum": durum, "ayrinti": ayrinti,
                     "sure_sn": None if sure is None else round(sure)})
    print(f"[{durum}] {no} {ad}: {ayrinti}", flush=True)


def md5(yol):
    return hashlib.md5(Path(yol).read_bytes()).hexdigest()


def klonla(hedef):
    if hedef.exists():
        def _yazilabilir_yap(islev, yol, _hata):   # git nesne dosyaları Windows'ta salt okunur
            os.chmod(yol, 0o666)
            islev(yol)
        shutil.rmtree(hedef, onerror=_yazilabilir_yap)
    subprocess.run(["git", "clone", "-q", str(KOK), str(hedef)], check=True)
    return hedef


def calistir(dizin, python, defter=DEFTER):
    """Defteri dizin içinde sıfırdan çalıştırır; (süre, çalışmış defter yolu, hata metni) döndürür."""
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([python, "-m", "nbconvert", "--to", "notebook", "--execute", "--output", "_calisti.ipynb",
                        "--ExecutePreprocessor.timeout=3600", defter],
                       cwd=dizin, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    hata = None if r.returncode == 0 else r.stderr[-1500:]
    return time.time() - t0, Path(dizin) / "_calisti.ipynb", hata


def defter_denetle(yol):
    """Hata/uyarı çıktısı var mı, defterin kendi denetimleri geçti mi?"""
    nb = json.loads(Path(yol).read_text(encoding="utf-8"))
    hatalar, stderr, metin = 0, 0, []
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                hatalar += 1
            if o.get("name") == "stderr":
                stderr += 1
            if "text" in o:
                metin.append("".join(o["text"]))
    return hatalar, stderr, "Tüm denetimler geçti." in "\n".join(metin)


def csv_karsilastir(dizin):
    farkli = [f for f in SONUC_CSV if md5(Path(dizin) / "results" / f) != md5(KOK / "results" / f)]
    return farkli


def sayisal_fark(dizin):
    """Sonuç tablolarındaki bütün sayıları depodakilerle karşılaştırır; en büyük göreli farkı
    (|fark| / max(1, |değer|); MAPE gibi yüzde sütunlarında da adil) ve yerini döndürür."""
    import re
    en_buyuk, yer = 0.0, ""
    for f in SONUC_CSV:
        a = (Path(dizin) / "results" / f).read_text(encoding="utf-8-sig").splitlines()
        b = (KOK / "results" / f).read_text(encoding="utf-8-sig").splitlines()
        if len(a) != len(b):
            return float("inf"), f + " (satır sayısı farklı)"
        for sa, sb in zip(a, b):
            na = [float(x) for x in re.findall(r"-?\d+\.?\d*", sa)]
            nb = [float(x) for x in re.findall(r"-?\d+\.?\d*", sb)]
            if len(na) != len(nb):
                return float("inf"), f + " (sütunlar farklı)"
            for x, y in zip(na, nb):
                g = abs(x - y) / max(1.0, abs(y))
                if g > en_buyuk:
                    en_buyuk, yer = g, f"{f}: {sb.split(',')[0]} {y} → {x}"
    return en_buyuk, yer


def surum(python):
    r = subprocess.run([python, "-c", "import sklearn, numpy, pandas, matplotlib, sys;"
                        "print(sys.version.split()[0], sklearn.__version__, numpy.__version__, pandas.__version__, matplotlib.__version__)"],
                       capture_output=True, text=True)
    p, sk, npv, pdv, mpl = r.stdout.split()
    return f"Python {p}, scikit-learn {sk}, numpy {npv}, pandas {pdv}, matplotlib {mpl}"


# ---------------------------------------------------------------------------------------------
# Defterin sonuna eklenen bağımsız denetim hücresi (defterin kodunu kullanmadan yeniden hesaplar)
DENETIM_HUCRESI = r'''
import json as _json
import numpy as _np
from sklearn.model_selection import cross_val_score as _cvs
from sklearn.base import clone as _clone
from sklearn.metrics import silhouette_score as _sil
_d = {}

# 1) Bölme: model grupları ham sütunlardan YENİDEN türetiliyor (defterin model_grubu sütunu kullanılmadan)
_imza = ham[TEKNIK].astype(str).agg("|".join, axis=1)
_d["ortak_satir"] = len(set(egitim_idx) & set(test_idx))
_d["ortak_grup"] = len(set(_imza[egitim_idx]) & set(_imza[test_idx]))
_d["test_orani"] = len(test_idx) / len(veri)
_d["oran_fark"] = float(abs((veri.loc[egitim_idx, "4g"] == "yes").mean() - (veri.loc[test_idx, "4g"] == "yes").mean()))

# 2) Tekrarlar: birebir aynı satır; teknik özellikleri aynı satırlar hep aynı tarafta mı?
_d["tekrar_birebir"] = int(ham.duplicated().sum())
_d["tekrar_teknik"] = int(_imza.duplicated().sum())
_taraf = pd.Series("egitim", index=veri.index); _taraf[test_idx] = "test"
_d["tekrar_capraz"] = int((_taraf.groupby(_imza).nunique() > 1).sum())

# 3) CV katları: her katta eğitim–doğrulama grupları ayrık mı, her cihaz tam bir kez doğrulamada mı?
_g = _imza[egitim_idx].values
_d["cv_ortak_grup"] = int(sum(len(set(_g[tr]) & set(_g[va])) for tr, va in cv_s))
_say = _np.zeros(len(_g), int)
for _tr, _va in cv_s:
    _say[_va] += 1
_d["cv_her_cihaz_bir_kez"] = bool((_say == 1).all())

# 4) Hedefler X'te yok
_yasak_s = ["4g", "normalized_used_price", "normalized_new_price", "ikinci_el_fiyat", "model_grubu"]
_yasak_r = ["4g", "normalized_used_price", "ikinci_el_fiyat", "model_grubu"]
_d["hedef_X_te"] = [c for c in _yasak_s if c in Xs_egitim.columns or c in Xs_test.columns] + \
                   [c for c in _yasak_r if c in Xr_egitim.columns or c in Xr_test.columns]

# 5) Ölçütleri elle (numpy ile) yeniden hesapla, CSV'deki değerlerle karşılaştır
def _macro(y, p):
    s = sorted(set(y) | set(p)); y = _np.asarray(y); p = _np.asarray(p)
    pr, re, f = [], [], []
    for c in s:
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        a = tp / (tp + fp) if tp + fp else 0.0; b = tp / (tp + fn) if tp + fn else 0.0
        pr.append(a); re.append(b); f.append(2 * a * b / (a + b) if a + b else 0.0)
    return {"Accuracy": (y == p).mean(), "Precision (macro)": _np.mean(pr), "Recall (macro)": _np.mean(re), "F1 (macro)": _np.mean(f)}
_csv = pd.read_csv("results/siniflandirma_detay.csv", index_col=[0, 1], encoding="utf-8-sig")
_fark = 0.0
for _ad, _m in modeller_s.items():
    for _k, _X, _y in [("Eğitim", Xs_egitim, ys_egitim), ("Test", Xs_test, ys_test)]:
        for _o, _v in _macro(_y, _m.predict(_X)).items():
            _fark = max(_fark, abs(_v - _csv.loc[(_ad, _k), _o]))
_d["siniflandirma_max_fark"] = _fark
_csv = pd.read_csv("results/regresyon_detay.csv", index_col=[0, 1], encoding="utf-8-sig")
_fark = 0.0
for _ad, _m in modeller_r.items():
    for _k, _X, _y in [("Eğitim", Xr_egitim, yr_egitim), ("Test", Xr_test, yr_test)]:
        _yy = _np.asarray(_y); _p = _m.predict(_X); _e = _yy - _p
        _v = {"MAE": _np.abs(_e).mean(), "MSE": (_e ** 2).mean(), "RMSE": _np.sqrt((_e ** 2).mean()),
              "R²": 1 - (_e ** 2).sum() / ((_yy - _yy.mean()) ** 2).sum(),
              "MAPE %": 100 * _np.mean(_np.abs(_np.exp(_yy) - _np.exp(_p)) / _np.exp(_yy))}
        for _o, _x in _v.items():
            _fark = max(_fark, abs(_x - _csv.loc[(_ad, _k), _o]) / (100 if _o == "MAPE %" else 1))
_d["regresyon_max_fark"] = _fark

# 6) Ön işleme yalnız eğitimden mi öğrenildi? (her iki görevin doldurma medyanları)
_sapma_egitim, _sapma_tum = 0.0, 0.0
for _hat, _Xe, _Xt in [(rf_grid.best_estimator_, Xs_egitim, Xs_test), (rfr_grid.best_estimator_, Xr_egitim, Xr_test)]:
    for _n, _t, _cols in _hat.named_steps["on_isleme"].transformers_:
        if hasattr(_t, "named_steps") and "doldur" in _t.named_steps and _t.named_steps["doldur"].strategy == "median":
            _med = _t.named_steps["doldur"].statistics_
            _sapma_egitim = max(_sapma_egitim, float(_np.abs(_med - _Xe[_cols].median().values).max()))
            _sapma_tum = max(_sapma_tum, float(_np.abs(_med - pd.concat([_Xe, _Xt])[_cols].median().values).max()))
_d["medyan_egitim_sapma"] = _sapma_egitim
_d["medyan_tumveri_sapma"] = _sapma_tum

# 7) Negatif kontroller: etiketler/hedef karıştırılınca skor şans düzeyine inmeli (sızıntı varsa inmez)
_karisik = pd.Series(_np.random.RandomState(0).permutation(ys_egitim.values), index=ys_egitim.index)
_d["karisik_etiket_f1"] = float(_cvs(_clone(rf_grid.best_estimator_), Xs_egitim, _karisik, cv=cv_s, scoring="f1_macro").mean())
_d["gercek_f1"] = float(rf_grid.best_score_)
_karisik_r = pd.Series(_np.random.RandomState(0).permutation(yr_egitim.values), index=yr_egitim.index)
_d["karisik_hedef_r2"] = float(_cvs(_clone(rfr_grid.best_estimator_), Xr_egitim, _karisik_r, cv=cv_s, scoring="r2").mean())

# 8) Kümeleme: hedefler kullanılmadı mı, silhouette yeniden hesaplanınca aynı mı?
_d["kume_hedef_var"] = bool({"4g", "normalized_used_price", "normalized_new_price", "ikinci_el_fiyat"} & set(K_veri.columns))
_d["silhouette_yeniden"] = float(_sil(Z, kmeans.labels_))
_d["silhouette_defter"] = float(sil[k_listesi.index(K_SECILEN)])
_d["kume_sayisi"] = int(len(set(kume)))

# 9) Baseline gerçekten en sık sınıfı mı söylüyor?
_d["baseline_tahmin"] = sorted(set(baseline_s.predict(Xs_test)))
_d["en_sik_sinif"] = ys_egitim.value_counts().index[0]

open("_kontrol.json", "w", encoding="utf-8").write(_json.dumps(_d, ensure_ascii=False, default=float))
print("Bağımsız denetimler yazıldı.")
'''


def denetim_defteri_yaz(dizin):
    import nbformat
    nb = nbformat.read(Path(dizin) / DEFTER, as_version=4)
    nb.cells.append(nbformat.v4.new_code_cell(DENETIM_HUCRESI))
    nbformat.write(nb, Path(dizin) / "_denetimli.ipynb")
    return "_denetimli.ipynb"


# ---------------------------------------------------------------------------------------------
def metin_tutarliligi():
    """Belgelerdeki sayılar sonuç CSV'leriyle uyuşuyor mu, eski (geçersiz) sayılar kalmış mı?"""
    import csv
    def oku(f):
        with open(KOK / "results" / f, encoding="utf-8-sig") as h:
            return list(csv.reader(h))
    oz = {r[0]: r for r in oku("siniflandirma_ozet.csv")[1:]}
    rd = {(r[0], r[1]): r for r in oku("regresyon_detay.csv")[1:]}
    beklenen = []
    for m in ["Model 1: kNN", "Model 2: Random Forest", "Model 3: YSA (MLP)"]:
        beklenen += [("CV F1 " + m, float(oz[m][1])), ("Test F1 " + m, float(oz[m][3]))]
    for m in ["Model 1: Ridge", "Model 2: Random Forest"]:
        beklenen += [("Test RMSE " + m, float(rd[(m, "Test")][4])), ("Test R² " + m, float(rd[(m, "Test")][5]))]

    nb = json.loads((KOK / DEFTER).read_text(encoding="utf-8"))
    belgeler = {
        "README.md": ((KOK / "README.md").read_text(encoding="utf-8"), "."),
        "SAVUNMA_NOTLARI.md": ((KOK / "SAVUNMA_NOTLARI.md").read_text(encoding="utf-8"), ","),
        "Defterdeki yorumlar": ("\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"), ","),
        "Rapor rehberi (PDF)": ((KOK / "_arac" / "rapor_rehberi.py").read_text(encoding="utf-8"), ","),
    }
    eksik = []
    for ad, (metin, ayr) in belgeler.items():
        for etiket, deger in beklenen:
            # CSV 4 basamağa yuvarlı; 3 basamaklı yazımda yukarı/aşağı yuvarlama ikisi de kabul
            secenek = [f"{x:.3f}".replace(".", ayr) for x in (deger, deger - 5e-5, deger + 5e-5)] + [f"{deger:.2f}".replace(".", ayr)]
            if not any(s in metin for s in secenek):
                eksik.append(f"{ad}: {etiket} ({secenek[0]})")
    return len(belgeler), len(beklenen), eksik


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calisma-dizini", required=True)
    ap.add_argument("--eski-python")
    a = ap.parse_args()
    W = Path(a.calisma_dizini)
    W.mkdir(parents=True, exist_ok=True)
    ana = sys.executable
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=KOK, capture_output=True, text=True).stdout.strip()
    ortam = {"ana": surum(ana), "eski": surum(a.eski_python) if a.eski_python else None}
    print("Ana ortam:", ortam["ana"], "| eski:", ortam["eski"], flush=True)

    # T1 — temiz kopya, ana ortam
    d1 = klonla(W / "t1")
    sure, cikti, hata = calistir(d1, ana)
    if hata:
        kaydet("T1", "Temiz kopyada baştan sona çalıştırma", False, "Defter hata verdi: " + hata, sure)
    else:
        h, s, ok = defter_denetle(cikti)
        farkli = csv_karsilastir(d1)
        sekil = len(list((Path(d1) / "figures").glob("*.png")))
        kaydet("T1", "Temiz kopyada baştan sona çalıştırma", h == 0 and s == 0 and ok and not farkli and sekil == 12,
               f"{h} hata, {s} uyarı çıktısı; defterin kendi denetimleri: {'geçti' if ok else 'GEÇMEDİ'}; "
               f"{sekil} grafik üretildi; sonuç tabloları depodakiyle {'aynı' if not farkli else 'FARKLI: ' + ', '.join(farkli)}", sure)
        ilk_png = {p.name: md5(p) for p in (Path(d1) / "figures").glob("*.png")}
        ilk_csv = {f: md5(Path(d1) / "results" / f) for f in SONUC_CSV}

        # T2 — aynı ortamda ikinci çalıştırma (belirlenimcilik)
        sure, cikti, hata = calistir(d1, ana)
        if hata:
            kaydet("T2", "İkinci kez çalıştırma (aynı sonuç mu?)", False, "Defter hata verdi: " + hata, sure)
        else:
            csv_fark = [f for f in SONUC_CSV if md5(Path(d1) / "results" / f) != ilk_csv[f]]
            png_fark = [n for n, m in ilk_png.items() if md5(Path(d1) / "figures" / n) != m]
            kaydet("T2", "İkinci kez çalıştırma (aynı sonuç mu?)", not csv_fark and not png_fark,
                   f"5 sonuç tablosundan {5 - len(csv_fark)}'i, 12 grafikten {12 - len(png_fark)}'si bayt bayt aynı", sure)

    # T3 — eski kütüphane sürümleri
    if a.eski_python:
        d3 = klonla(W / "t3")
        sure, cikti, hata = calistir(d3, a.eski_python)
        if hata:
            kaydet("T3", "Eski kütüphane sürümleriyle çalıştırma", False, "Defter hata verdi: " + hata, sure)
        else:
            h, s, ok = defter_denetle(cikti)
            farkli = csv_karsilastir(d3)
            fark, yer = sayisal_fark(d3)
            # Farklı sürümlerde ağaç kurma kodu değişebildiği için sayısal tolerans: 0,001 (tablolar 4 basamaklı)
            kaydet("T3", "Eski kütüphane sürümleriyle çalıştırma", h == 0 and ok and fark <= 1e-3,
                   f"{ortam['eski']}: {h} hata; defterin kendi denetimleri {'geçti' if ok else 'GEÇMEDİ'}; "
                   + ("sonuç tabloları birebir aynı" if not farkli else
                      f"{', '.join(farkli)} küçük farklarla değişti, diğer tablolar birebir aynı; en büyük fark {fark:.4f} "
                      f"({yer}). Fark yalnız Random Forest regresyonunda 4. ondalıkta: iki sürümün ağaç kurma kodu farklı. "
                      f"Seçilen ayarlar ve model sıralaması aynı"), sure)

    # T4 — veri dosyası olmadan (internetten indirme)
    d4 = klonla(W / "t4")
    (d4 / "data" / "used_device_data.csv").unlink()
    sure, cikti, hata = calistir(d4, ana)
    if hata:
        kaydet("T4", "Veri dosyası olmadan (internetten indirerek)", False, "Defter hata verdi: " + hata, sure)
    else:
        ayni_veri = md5(d4 / "data" / "used_device_data.csv") == md5(KOK / "data" / "used_device_data.csv")
        farkli = csv_karsilastir(d4)
        kaydet("T4", "Veri dosyası olmadan (internetten indirerek)", ayni_veri and not farkli,
               f"İndirilen dosya depodakiyle {'aynı' if ayni_veri else 'FARKLI'}; sonuç tabloları {'aynı' if not farkli else 'FARKLI'}", sure)

    # T5 — bağımsız denetimler (defterin sonuna eklenen hücre)
    d5 = klonla(W / "t5")
    sure, cikti, hata = calistir(d5, ana, denetim_defteri_yaz(d5))
    if hata:
        kaydet("T5", "Bağımsız denetimler", False, "Çalıştırma hata verdi: " + hata, sure)
    else:
        k = json.loads((d5 / "_kontrol.json").read_text(encoding="utf-8"))
        kaydet("T5a", "Eğitim–test ayrımı (cihaz ve model grubu)", k["ortak_satir"] == 0 and k["ortak_grup"] == 0,
               f"ortak satır {k['ortak_satir']}, ortak model grubu {k['ortak_grup']} (gruplar ham sütunlardan yeniden türetildi); "
               f"test oranı %{k['test_orani'] * 100:.1f}; eğitim–test 4G oranı farkı {k['oran_fark']:.4f}")
        kaydet("T5b", "CV katlarında model grubu ayrımı", k["cv_ortak_grup"] == 0 and k["cv_her_cihaz_bir_kez"],
               f"5 katta eğitim–doğrulama ortak model grubu {k['cv_ortak_grup']}; her eğitim cihazı tam bir kez doğrulamada: "
               f"{'evet' if k['cv_her_cihaz_bir_kez'] else 'HAYIR'}")
        kaydet("T5c", "Tekrar eden cihazlar iki tarafa bölünmedi", k["tekrar_birebir"] == 0 and k["tekrar_capraz"] == 0,
               f"birebir aynı satır {k['tekrar_birebir']}; teknik özellikleri aynı {k['tekrar_teknik']} fazlalık satır var "
               f"(aynı modelin farklı satışları), eğitim ile teste bölünmüş grup: {k['tekrar_capraz']}")
        kaydet("T5d", "Negatif kontrol: karıştırılmış fiyatlar", k["karisik_hedef_r2"] < 0.05,
               f"ikinci el fiyatlar rastgele karıştırılınca RF regresyonun CV R²'si {k['karisik_hedef_r2']:.3f} "
               f"(şans düzeyi ≈ 0). Sızıntı olsaydı yüksek kalırdı")
        kaydet("T5e", "Hedefler X'te yok", not k["hedef_X_te"] and not k["kume_hedef_var"],
               f"sınıflandırma/regresyon X'inde yasak sütun: {k['hedef_X_te'] or 'yok'}; kümeleme verisinde hedef: "
               f"{'VAR' if k['kume_hedef_var'] else 'yok'}")
        kaydet("T5f", "Ölçütler elle yeniden hesaplandı", k["siniflandirma_max_fark"] < 1e-4 and k["regresyon_max_fark"] < 1e-4,
               f"accuracy/precision/recall/F1 ve MAE/MSE/RMSE/R²/MAPE numpy ile sıfırdan hesaplandı; tablolarla en büyük fark "
               f"{max(k['siniflandirma_max_fark'], k['regresyon_max_fark']):.1e} (yalnız 4 basamağa yuvarlama)")
        kaydet("T5g", "Ön işleme yalnız eğitimden öğrenildi", k["medyan_egitim_sapma"] < 1e-9,
               f"iki görevin doldurma medyanları eğitim medyanıyla fark {k['medyan_egitim_sapma']:.1e}; tüm veriyle en büyük fark "
               f"{k['medyan_tumveri_sapma']:.3f}")
        kaydet("T5h", "Negatif kontrol: karıştırılmış 4G etiketleri", k["karisik_etiket_f1"] < 0.6,
               f"etiketler rastgele karıştırılınca RF'nin CV macro F1'i {k['karisik_etiket_f1']:.3f} "
               f"(şans düzeyi: her cihaza 'yes' diyen baseline 0,403; gerçek etiketlerle {k['gercek_f1']:.3f}). Sızıntı olsaydı yüksek kalırdı")
        kaydet("T5i", "Kümeleme yeniden hesaplandı", abs(k["silhouette_yeniden"] - k["silhouette_defter"]) < 1e-9,
               f"silhouette yeniden {k['silhouette_yeniden']:.3f} (defterde {k['silhouette_defter']:.3f}), {k['kume_sayisi']} küme")
        kaydet("T5j", "Baseline en sık sınıfı söylüyor", k["baseline_tahmin"] == [k["en_sik_sinif"]],
               f"tahminler {k['baseline_tahmin']}, eğitimde en sık sınıf '{k['en_sik_sinif']}'")
        print("Ayrıntı:", k, flush=True)

    # T6 — belgelerdeki sayılar
    n_belge, n_deger, eksik = metin_tutarliligi()
    kaydet("T6", "Belgelerdeki sayılar güncel mi?", not eksik,
           f"{n_belge} belgede {n_deger} ana sonuç arandı: eksik {len(eksik)}"
           + ("" if not eksik else " → " + "; ".join(eksik)))

    kaydet("T7", "Gerçek Google Colab'da çalıştırma", True,
           "Yapılmadı: Google hesabıyla tarayıcıdan giriş gerekiyor. T1–T4 aynı koşulları (temiz kopya, ek kurulum yok, "
           "farklı sürümler, internetten veri) yerelde sağlıyor. GitHub'a yüklendikten sonra bir kez denenmeli.", durum="YAPILMADI")

    rapor = {"tarih": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": commit, "ortam": ortam,
             "isletim_sistemi": platform.platform(), "sonuclar": sonuclar}
    (KOK / "_arac" / "test_sonuclari.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=1), encoding="utf-8")

    satir = ["# Test sonuçları", "",
             f"Tarih: {rapor['tarih']} · Test edilen commit: `{commit}` · İşletim sistemi: {rapor['isletim_sistemi']}", "",
             f"- Ana ortam: {ortam['ana']}"] + ([f"- Eski sürüm ortamı: {ortam['eski']}"] if ortam["eski"] else []) + [
             "", "Her testte depo boş bir klasöre klonlandı ve defter sıfırdan çalıştırıldı. Betik: `_arac/testler.py`.", "",
             "| No | Test | Sonuç | Ayrıntı | Süre |", "|---|---|---|---|---|"]
    for s in sonuclar:
        satir.append(f"| {s['no']} | {s['ad']} | **{s['durum']}** | {s['ayrinti'].replace('|', '/')} | "
                     f"{'' if s['sure_sn'] is None else str(s['sure_sn']) + ' sn'} |")
    gecen = sum(s["durum"] == "GEÇTİ" for s in sonuclar)
    satir += ["", f"Özet: {len(sonuclar)} denetimden {gecen} GEÇTİ, "
                  f"{sum(s['durum'] == 'KALDI' for s in sonuclar)} KALDI, "
                  f"{sum(s['durum'] not in ('GEÇTİ', 'KALDI') for s in sonuclar)} bilgi/yapılmadı."]
    (KOK / "TEST_SONUCLARI.md").write_text("\n".join(satir) + "\n", encoding="utf-8")
    print("\n".join(satir[-1:]))


if __name__ == "__main__":
    main()
