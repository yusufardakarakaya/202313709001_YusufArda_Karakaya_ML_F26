# BMM4111 Makine Öğrenmesi — Dönem Ödevi

**Bir veri kümesi, üç problem: ikinci el telefonlarda fiyat, 4G desteği ve cihaz grupları**

Tüm çalışma tek bir Jupyter/Colab defterindedir: [`telefon_ml_odev.ipynb`](telefon_ml_odev.ipynb)

## Veri kümesi

**Used Phones & Tablets Pricing Dataset** (Kaggle)
<https://www.kaggle.com/datasets/ahsan81/used-handheld-device-data>, lisans: CC0 (kamu malı)

- İkinci el / yenilenmiş olarak satılan 3.454 telefon ve tablet, 15 sütun.
- Sayısal sütunlar: ekran (cm), arka/ön kamera (MP), dahili hafıza (GB), RAM (GB), batarya (mAh), ağırlık (g), çıkış yılı (2013–2020), kullanım süresi (gün), yeni fiyat, ikinci el fiyat.
- Kategorik sütunlar: marka (34), işletim sistemi, 4G, 5G.
- Fiyatlar veriyi paylaşan tarafından logaritmik ("normalized") verilmiş; para birimi belirtilmemiş.
- Ham dosya `data/used_device_data.csv` olarak depodadır. Dosya yoksa defter onu Kaggle'dan kendisi indirir (üyelik gerekmez).

| Görev | Hedef | Özellikler | Modeller |
|---|---|---|---|
| Sınıflandırma | `4g` (cihaz 4G destekliyor mu?) | 10 teknik özellik (fiyatlar hariç) | Baseline (en sık sınıf), kNN, Random Forest, YSA (MLP) |
| Regresyon | `normalized_used_price` (log ikinci el fiyat) | 10 teknik özellik + kullanım süresi + yeni fiyat (`4g` hariç) | Baseline (ortalama), Ridge, Random Forest |
| Kümeleme | — | 5 donanım özelliği (ekran, ağırlık, batarya, ön kamera, hafıza) | K-Means (k = 4; silhouette + dirsek ile seçildi) |

## Çalıştırma

**Google Colab:** doğrudan açmak için: <https://colab.research.google.com/github/yusufardakarakaya/202313709001_YusufArda_Karakaya_ML_F26/blob/main/telefon_ml_odev.ipynb>

Ya da <https://colab.research.google.com/> adresinde *Dosya → Not defteri aç → GitHub* sekmesine bu deponun adresini yapıştırın,
`telefon_ml_odev.ipynb` dosyasını açıp *Çalışma zamanı → Tümünü çalıştır* deyin. Ek kurulum gerekmez. Çalışma 1–2 dakika sürer.

**Yerel:**

```bash
pip install -r requirements.txt
jupyter notebook telefon_ml_odev.ipynb
```

Defter çalışınca grafikler `figures/`, sonuç tabloları `results/` klasörüne yazılır.

## Deney tasarımı (özet)

- **Satır silinmedi.** Uç değerler (tuşlu telefonların 10 MB hafızası, tabletlerin 30 cm ekranı) gerçek cihazlara ait. Eksik değerler (en çok arka kamerada, %5) pipeline içinde eğitim medyanıyla doldurulur.
- **Bölme model grubuna göre gruplu ve tabakalı yapıldı.** Teknik özellikleri birebir aynı cihazlar (aynı modelin farklı satışları; 374 fazlalık satır) tek grup sayılır ve hep aynı tarafta kalır. 4G oranı iki tarafta da korunur. CV katları da aynı yöntemle gruplanır. Bölme fonksiyonu (`gruplu_tabakali_katlar`) kütüphane sürümünden bağımsız olsun diye defterde elle yazıldı. Eğitim: 2.763 cihaz / 2.464 model grubu, test: 691 cihaz / 616 model grubu.
- Doldurma, `log1p` (hafıza), standartlaştırma ve one-hot kodlama `Pipeline` içindedir; hepsi yalnız eğitim verisinden öğrenilir.
- **Sızıntı deneyi:** "Aynı modelin ortalama ikinci el fiyatı" özelliği tüm veriden hesaplanınca Random Forest'ın CV RMSE'si 0,229'dan 0,069'a düşer (R² 0,848 → 0,986). Aynı özellik yalnız eğitim katından öğrenilince (TargetEncoder, pipeline içinde) hiçbir katkısı kalmaz (0,229).
- **Zaman:** 2013–2018 cihazlarıyla eğitilip 2019–2020 cihazlarında ölçülünce RMSE 0,236; yeni cihazlar ≈ %5 ucuz tahmin ediliyor.
- Tekrar üretilebilirlik: `SEED = 42`.
- **Otomatik testler:** `_arac/testler.py` depoyu boş bir klasöre kopyalayıp defteri sıfırdan çalıştırır (iki kez, eski kütüphane sürümleriyle ve veri dosyası olmadan) ve sonuçları bağımsız olarak yeniden hesaplar. Sonuçlar: [`TEST_SONUCLARI.md`](TEST_SONUCLARI.md).

## Sonuçlar (test kümesi; testteki model grupları eğitimde yok)

| Sınıflandırma (4G) | CV macro F1 | Eğitim | Test | Test Accuracy |
|---|---|---|---|---|
| Baseline (en sık sınıf) | 0.403 | 0.403 | 0.403 | 0.676 |
| kNN (k = 15) | 0.867 | 0.884 | 0.859 | 0.874 |
| Random Forest (derinlik 8, yaprak 5) | 0.867 | 0.888 | 0.854 | 0.871 |
| YSA (MLP, 64-32, α = 0.01) | 0.870 | 0.863 | 0.854 | 0.868 |

| Regresyon, log fiyat (eğitim / test) | CV RMSE | MAE | RMSE | R² | MAPE (fiyat) |
|---|---|---|---|---|---|
| Baseline (ortalama) | 0.587 | 0.449 / 0.456 | 0.587 / 0.595 | 0.000 / −0.001 | %55.4 / %55.7 |
| Ridge (α = 10) | 0.236 | 0.181 / 0.182 | 0.232 / 0.232 | 0.844 / 0.848 | %19.0 / %19.1 |
| Random Forest (derinlik 8) | 0.232 | 0.138 / 0.171 | 0.169 / 0.217 | 0.918 / 0.866 | %14.1 / %17.7 |

MAPE, log değer yerine fiyat ölçeğinde (`exp`) hesaplandı.

Kümeleme: K-Means, k = 4, silhouette = 0.454. Bulunan kümeler: standart/bütçe akıllı telefon (%63), yeni nesil güçlü akıllı telefon (%26), tablet (%9) ve tuşlu/basit telefon (%1).

## Depo içeriği

```
telefon_ml_odev.ipynb   # tüm kod, açıklamalar ve çıktılar
data/                   # ham veri (used_device_data.csv)
figures/                # defterin ürettiği grafikler
results/                # defterin ürettiği sonuç tabloları (CSV)
requirements.txt
TEST_SONUCLARI.md       # otomatik test sonuçları (_arac/testler.py)
_arac/testler.py        # otomatik test betiği
```

Test edilen sürümler: Python 3.13 + scikit-learn 1.10 / pandas 2.2 / numpy 2.2 ve scikit-learn 1.5 / numpy 2.1 (ayrıntı: TEST_SONUCLARI.md).
