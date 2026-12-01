# Proje incelemesi · BTK Datathon 2026

## Sonuç

Ön işleme sonrasında aynı Ridge modelinin beş kat ortalama mutlak hatası 7,0605 puandan 7,0177 puana indi. Her katın doğrulama öğrencileri iki deneyde aynıdır. Yaklaşık 0,043 puanlık fark paket etkisidir; tek bir işlemin katkısı veya istatistiksel anlamlılık bu deneyle belirlenemez. Asıl iyileştirme, veri kalitesindeki değişimin ve hangi bilginin hangi aşamada kullanıldığının denetlenebilir hâle gelmesidir.

## Bulgular ve yapılan düzeltmeler

| Alan | İncelemede görülen durum | Düzenleme ve kanıt |
|---|---|---|
| Kaynak ve şema | Yalnızca iki dosyanın sütunlarını karşılaştırmak, ikisinde de aynı alanın eksik olmasını kaçırıyordu. Anonim Kaggle bağlantısı 404 döndürüyordu. | Beklenen alanlar, kimlikler, kümeler arası örtüşme, etiket ve gönderim şablonu doğrulanıyor. README'de yarışma adresi ve üç CSV için içerik eşleşmesi denetlenmiş, belirli revizyona sabitlenmiş ikinci kaynak var. |
| İstatistik ve görselleştirme | Dağılımlar görülebiliyordu; uç gözlemlerin veya değişkenler arası ilişkinin büyüklüğü açık değildi. | IQR, varyans, çarpıklık, Pearson ve Spearman katsayıları eklendi. Hedef ile proje kalitesi için r=0,541, sıra korelasyonu 0,564 (n=10.000). Altıgen yoğunluk grafiği üst üste binen gözlemleri sayıyla gösteriyor. |
| Benzerlik | İki uzaklık matrisi vardı; ölçü seçiminin öğrenci eşleşmesini nasıl etkilediği açıklanmıyordu. | Sabit 12 profilde Öklid ve Manhattan 7 öğrencide aynı en yakın komşuyu seçti. Teknik Öklid ile mentor metninin TF–IDF kosinüs benzerliği 3 öğrencide örtüştü. Bu örneklemden tüm öğrenciler hakkında oran çıkarılmaz. |
| Ön işleme | Eksiklerin sıfırlanması raporlanıyordu, ancak hangi değerin hangi yöntemle doldurulduğu izlenemiyordu. | Alan bazında denklik, staj ve GitHub kuralları, önce/sonra boyut, tekrar ve IQR sayımları kaydediliyor. Aynı öğrenci birden çok kurala uyabileceğinden kural sayıları toplanmaz. |
| Rastgele doğrulama | Aynı tohum kullanılmıştı; katlar her çağrıda yeniden kuruluyordu. | Aynı kat listesi iki Ridge deneyine doğrudan veriliyor. Kimlik ve hedef girdilerden çıkarılıyor. Kategori, kelime sözlüğü, medyan ve ölçek sadece ilgili eğitim katından öğreniliyor. Dört hata ölçütüyle birlikte kat büyüklükleri ve süreler de raporlanıyor. |
| Zamansal kontrol | En son yıl değerlendirmesi, bütün yılların sonuçlarına göre seçilen yaklaşımla yapılıyordu. Son yıl etiketleri böylece model seçimini etkileyebiliyordu. | Dört yaklaşım önceden sabitlendi. Her biri yalnız geçmiş yıllarla eğitilip aynı son yıl grubunda sınanıyor. Tüm yılların kat dışı hatasıyla yapılan yarışma modeli seçimi ayrı tutuluyor. |
| Anlatılabilirlik ve teslim | Spyder akışı yalnız yereldeydi; sunuma hazır dosya ve veri olmadan çalışabilen regresyon testleri yoktu. | Türkçe açıklamalar, hücre tekrarına dayanıklı değişken sözlükleri, otomatik testler, toplu sonuçlar ve çevrimdışı PDF sunumu eklendi. Ekip README'deki komutlarla sunumu veriden yeniden üretebilir. |

## Veri kalitesi · önce ve sonra

| Ölçü | Eğitim | Test |
|---|---:|---:|
| Öğrenci sayısı | 10.000 → 10.000 | 10.000 → 10.000 |
| Öznitelik sayısı, kimlik ve hedef hariç, one-hot/TF–IDF öncesi | 45 → 54 | 45 → 54 |
| Yinelenen profiller, aynı özgün alanlar üzerinden | 0 → 0 | 0 → 0 |
| Eksik hücre | 6.242 → 0 | 6.141 → 0 |
| Staj sayısı sıfırken boş süreye atanan sıfır | 1.361 | 1.319 |
| Medyanla doldurulan sayısal hücre | 4.881 | 4.822 |
| Staj sayısı sıfır ve süre pozitif olduğu için işaretlenen kayıt | 1.429 | 1.412 |
| Seçilen yedi alanda eğitim IQR eşiklerini aşan hücre | 1.217 → 1.217 | 1.261 → 1.261 |
| Sıkıştırmasız CSV, aynı serileştirme ayarlarıyla bayt | 5.693.595 → 6.364.595 | 5.625.749 → 6.296.644 |

Yeni dokuz özellik iki alan kuralı ve yedi eksiklik göstergesinden geliyor. Eğitimde staj sayısı pozitif, süresi eksik 296 kayıt için uygun gruptaki eğitim medyanı 8 ay. IQR işareti otomatik veri hatası sayılmadı. Örneğin yıldız ortalaması dolu 9.090 eğitim öğrencisinden 450'si Tukey eşiklerinin dışında. Buradaki sayı ölçümün alışılmadık olduğunu gösterir; geçersizliğini kanıtlamaz.

## Zaman kontrolünün sonucu

2019–2025 döneminin 9.003 öğrencisiyle eğitilen dört yaklaşımın tamamı 2026 yılındaki aynı 997 öğrencide değerlendirildi. MAE ortalama tahmininde 15,123, yalnız metinde 11,685, yalnız tabloda 9,373 ve birleşik modelde 8,851 puan oldu. Birleşik modelin son yıldaki hatası rastgele kat doğrulamasındaki 7,018 puanın üzerinde. Bu fark zaman sıralı değerlendirmenin neden ayrı raporlandığını gösteriyor. [Zaman kontrolü tablosu](sonuclar/temporal_holdout_metrics.csv)

## Ödev metnine göre teslim durumu

- **§§1–4:** Problem sürekli skor tahmini, ana algoritma Ridge. Sınıfın tamamında veri ve algoritma benzersizliğini ders sorumlusu teyit eder.
- **§§5–6:** Betimsel analiz, canlı grafikler, üç yakınlık ölçüsü, temizleme, dönüşüm ve aynı protokolle iki deney çalışıyor. Metin için seyrek özellik çıkarımı, nadir terim filtresi ve kimlik dışlama kullanıldı. Sürekli hedefi yalnız hata incelemesinde aralıklara ayırıyoruz. Ayrı bir veri kaynağıyla birleştirme, PCA veya yumuşatma uygulanmadı; duyuru her yöntemin kullanılmasını istemiyor.
- **§§7–10:** Dört regresyon metriği, veri kalitesi karşılaştırması, öncesi–sonrası grafikler, metin/tablo ayrımı, son yıl ve alt grup analizleri üretildi. Sonuçların kapsamı yarışmanın gözlemsel skorudur. Test etiketleri verilmediği için test hatası bilinmiyor.
- **§§11–15:** Çevrimdışı sunum, kaynakça, kod, ortam, README ve toplu sonuçlar hazır. Orijinal CSV'ler `data/raw/`, işlenmiş eğitim/test dosyaları `results/03_preprocessing/` altında yerelde bulunur. Resmî teslimde bu dosyaları da ekleyin. Her iki öğrencinin gerçek katkısı kendi beyanlarıyla tamamlanmalı; sınıf içi anlatım ve bireysel soru-cevap ekibe aittir.

## Yeniden kontrol

`python -m unittest discover -s tests -v` şema/kimlik, eğitimden öğrenilen doldurma, kat dışı tahmin sırası ve Spyder hücresinin tekrar çalıştırılması kontrollerini yürütür. `python run_study.py` ve `python run_sensitivity.py` gerçek veri analizlerini, `python -m sunum.uret` sınıf sunumunu üretir. [Sonuç tabloları](sonuclar/) · [Sunum](../sunum/kariyer-analizi.pdf) · [Çalıştırma ve yöntem rehberi](../README.md)
