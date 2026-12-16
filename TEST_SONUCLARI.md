# Test sonuçları

Tarih: 2026-12-15 20:46 · Test edilen commit: `e9d4f9e` · İşletim sistemi: Windows-11-10.0.26300-SP0

- Ana ortam: Python 3.13.14, scikit-learn 1.10.0, numpy 2.2.6, pandas 2.2.3, matplotlib 3.11.2
- Eski sürüm ortamı: Python 3.13.14, scikit-learn 1.5.2, numpy 2.1.3, pandas 2.2.3, matplotlib 3.9.2

Her testte depo boş bir klasöre klonlandı ve defter sıfırdan çalıştırıldı. Betik: `_arac/testler.py`.

| No | Test | Sonuç | Ayrıntı | Süre |
|---|---|---|---|---|
| T1 | Temiz kopyada baştan sona çalıştırma | **GEÇTİ** | 0 hata, 0 uyarı çıktısı; defterin kendi denetimleri: geçti; 12 grafik üretildi; sonuç tabloları depodakiyle aynı | 83 sn |
| T2 | İkinci kez çalıştırma (aynı sonuç mu?) | **GEÇTİ** | 5 sonuç tablosundan 5'i, 12 grafikten 12'si bayt bayt aynı | 75 sn |
| T3 | Eski kütüphane sürümleriyle çalıştırma | **GEÇTİ** | Python 3.13.14, scikit-learn 1.5.2, numpy 2.1.3, pandas 2.2.3, matplotlib 3.9.2: 0 hata; defterin kendi denetimleri geçti; regresyon_ozet.csv, regresyon_detay.csv küçük farklarla değişti, diğer tablolar birebir aynı; en büyük fark 0.0001 (regresyon_ozet.csv: Model 2: Random Forest 0.2317 → 0.2318). Fark yalnız Random Forest regresyonunda 4. ondalıkta: iki sürümün ağaç kurma kodu farklı. Seçilen ayarlar ve model sıralaması aynı | 84 sn |
| T4 | Veri dosyası olmadan (internetten indirerek) | **GEÇTİ** | İndirilen dosya depodakiyle aynı; sonuç tabloları aynı | 75 sn |
| T5a | Eğitim–test ayrımı (cihaz ve model grubu) | **GEÇTİ** | ortak satır 0, ortak model grubu 0 (gruplar ham sütunlardan yeniden türetildi); test oranı %20.0; eğitim–test 4G oranı farkı 0.0002 |  |
| T5b | CV katlarında model grubu ayrımı | **GEÇTİ** | 5 katta eğitim–doğrulama ortak model grubu 0; her eğitim cihazı tam bir kez doğrulamada: evet |  |
| T5c | Tekrar eden cihazlar iki tarafa bölünmedi | **GEÇTİ** | birebir aynı satır 0; teknik özellikleri aynı 374 fazlalık satır var (aynı modelin farklı satışları), eğitim ile teste bölünmüş grup: 0 |  |
| T5d | Negatif kontrol: karıştırılmış fiyatlar | **GEÇTİ** | ikinci el fiyatlar rastgele karıştırılınca RF regresyonun CV R²'si -0.016 (şans düzeyi ≈ 0). Sızıntı olsaydı yüksek kalırdı |  |
| T5e | Hedefler X'te yok | **GEÇTİ** | sınıflandırma/regresyon X'inde yasak sütun: yok; kümeleme verisinde hedef: yok |  |
| T5f | Ölçütler elle yeniden hesaplandı | **GEÇTİ** | accuracy/precision/recall/F1 ve MAE/MSE/RMSE/R²/MAPE numpy ile sıfırdan hesaplandı; tablolarla en büyük fark 5.0e-05 (yalnız 4 basamağa yuvarlama) |  |
| T5g | Ön işleme yalnız eğitimden öğrenildi | **GEÇTİ** | iki görevin doldurma medyanları eğitim medyanıyla fark 0.0e+00; tüm veriyle en büyük fark 2.500 |  |
| T5h | Negatif kontrol: karıştırılmış 4G etiketleri | **GEÇTİ** | etiketler rastgele karıştırılınca RF'nin CV macro F1'i 0.407 (şans düzeyi: her cihaza 'yes' diyen baseline 0,403; gerçek etiketlerle 0.867). Sızıntı olsaydı yüksek kalırdı |  |
| T5i | Kümeleme yeniden hesaplandı | **GEÇTİ** | silhouette yeniden 0.454 (defterde 0.454), 4 küme |  |
| T5j | Baseline en sık sınıfı söylüyor | **GEÇTİ** | tahminler ['yes'], eğitimde en sık sınıf 'yes' |  |
| T6 | Belgelerdeki sayılar güncel mi? | **GEÇTİ** | 4 belgede 10 ana sonuç arandı: eksik 0, eski değer 0 |  |
| T7 | Gerçek Google Colab'da çalıştırma | **YAPILMADI** | Yapılmadı: Google hesabıyla tarayıcıdan giriş gerekiyor. T1–T4 aynı koşulları (temiz kopya, ek kurulum yok, farklı sürümler, internetten veri) yerelde sağlıyor. GitHub'a yüklendikten sonra bir kez denenmeli. |  |

Özet: 16 denetimden 15 GEÇTİ, 0 KALDI, 1 bilgi/yapılmadı.
