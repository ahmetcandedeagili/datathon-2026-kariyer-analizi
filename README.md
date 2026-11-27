# Öğrenci profilleri ve kariyer başarısı

[1 · Veriyi tanıma](01_veriyi_tanima.ipynb) · [2 · Veri temizleme](02_veri_temizleme.ipynb) · [3 · Model karşılaştırması](03_model_degerlendirme.ipynb)

Bu çalışma [Ahmetcan Dedeağılı'nın ilk keşif analizini](https://github.com/ahmetcandedeagili/datathon-2026-kariyer-analizi/tree/67b8f6dad587475990af92479102613baa845439) genişletir. Araştırma sorusu, mentor yorumlarının yarışma profili tamamlandığında eldeki tablo bilgilerine ne kadar tahmin gücü eklediğidir. Başarı etiketinin üretim formülü dosyalarda verilmemiştir. Bulgular yarışma skorunu tahmin etme bağlamında yorumlanmalıdır.

Bu veri madenciliği projesi, öğrencilerin akademik geçmişi, teknik becerileri ve mentor değerlendirmeleriyle 0–100 aralığındaki kariyer başarı skoru arasındaki ilişkiyi inceler. İlk adımda 10.000 eğitim ve 10.000 test kaydı üzerinden veri yapısını, dağılımları ve temizleme gerektiren kayıtları inceliyoruz.

## İlk bulgular

Yedi alanda eksik değer var. En az bir alanı eksik öğrencilerin oranı eğitimde **%42,94**, testte **%42,19**. En sık eksik olan alan toplam staj süresi. Eğitimde 296 öğrenci staj yaptığını bildirdiği hâlde süre alanı boş. Başka 1.429 öğrencide ise staj sayısı sıfırken süre pozitif. Bu iki grubun ayrı değerlendirilmesi gerekiyor.

![Eğitim ve test kümelerindeki yedi alanın eksik değer yüzdeleri](figures/eksik-degerler.png)

Her iki kümede de en yaygın hedef rol Backend Developer. AI Engineer rolünün payı eğitimde **%8,27**, testte **%11,71**. Bu fark, modelleme aşamasında doğrulama sonuçlarına rol bazında da bakmak için bir gerekçe sağlıyor.

![Her hedef rolün eğitim ve test kümelerindeki öğrenci yüzdesi](figures/hedef-roller.png)

Defter ayrıca hedef skorların ve mentor metin uzunluklarının dağılımını gösterir. Eğitim skorunun medyanı **77,81**. Her iki kümede de mentor metinlerinin ortanca uzunluğu **33 sözcük**.

## Temizlik ve model sonuçları

Eğitimde 6.242 ve testte 6.141 boş hücre vardı. Her iki kümede 10.000 satır korundu ve temiz tablolarda boş hücre kalmadı. Staj yaptığını bildiren ama süre vermeyen öğrencilere eğitimde gözlenen 8 aylık grup medyanı uygulandı. Eğitimde eksik iki GitHub alanı aynı 910 öğrencide birlikte görülüyor. Bunların 881'inin en az bir deposu bulunduğundan otomatik sıfırlama desteklenmiyor.

| Beş katlı doğrulama | MSE | MAE (puan) |
|---|---:|---:|
| Sabit ortalama | 230,65 | 12,31 |
| Mentor metni | 150,43 | 9,71 |
| Tablo | 92,61 | 7,27 |
| Tablo ve mentor metni | 86,93 | 7,02 |

2024–2026 yıllarının payı eğitimde %35,07, testte %62,20. Birleşik modelin yıl ağırlıklı MSE değeri 100,95. Model önceki yıllarda eğitilip 2026 başvurularında sınandığında MAE 8,85 puana çıkıyor. Gerçek puanı 50 veya altında olan 497 öğrencide beş katlı tahminlerin ortalama sapması +16,51 puan. Bunlar yerel doğrulama sonuçlarıdır.

## Anaconda Prompt ile çalıştırma

Projeyi indirdikten sonra Anaconda Prompt'u proje klasöründe açın ve aşağıdaki komutları çalıştırın.

```bat
conda env create -f environment.yml
conda activate kariyer-datathon
python -m ipykernel install --user --name kariyer-datathon --display-name "Python (kariyer-datathon)"
jupyter notebook
```

Sonraki açılışlarda proje klasöründe `conda activate kariyer-datathon` ve `jupyter notebook` komutları yeterlidir. Jupyter'da **Run → Run All Cells** ile analizi yeniden üretebilirsiniz.

### Yarışma verisine erişim

`train.csv`, `test_x.csv` (veya `test.csv`) ve `sample_submission.csv` dosyalarını projenin `data/` klasörüne koyabilirsiniz. Defter, KaggleHub önbelleğindeki kopyayı da bulur. Yerel kopya yoksa `kagglehub.competition_download("datathon-2026")` çağrısını kullanır. İndirme için yarışmaya erişebilen bir Kaggle hesabı gerekebilir. [Kaggle veri sayfası](https://www.kaggle.com/competitions/datathon-2026/data)

GitHub önizlemesinde toplu sonuçlar yer alır. Defteri kendi verinizle çalıştırdığınızda örnek öğrenci satırlarını ve mentor metinlerini de görebilirsiniz.


## Tekrar çalıştırma ve çıktı dosyaları

Üç defteri sırayla açıp her defterde **Run All Cells** seçin. İlk defter README grafiklerini yeniler. İkincisi önce ham eksikleri gösterir, gözlenen eğitim değerlerini geçici olarak gizleyerek doldurma seçeneklerini karşılaştırır ve eksikliği gösteren sütunlarla birlikte temiz tabloları üretir. Dosya parmak izleri ikinci defterin ilk çıktısındadır.

- `data/cleaned/train_clean.csv` ve `data/cleaned/test_clean.csv` yerel inceleme için tam eğitim verisiyle temizlenmiş tablolardır.
- Üçüncü defter ham dosyalardan başlar. Beş katlı doğrulamada her eğitim katı için doldurma, ölçekleme, kategori kodlama ve TF-IDF sözlüğü yeniden öğrenilir. Ortalama tahmin, yalnız metin, yalnız tablo ve birleşik model aynı öğrencilerde karşılaştırılır.
- Model seçimi yıl paylarıyla ağırlıklandırılmış MSE kullanır. MAE öğrenci puanı cinsinden sapmanın büyüklüğünü verir. Son yıl kontrolü ve grup hata tabloları üçüncü defterdedir.
- `data/submission.csv` test sırasındaki tüm öğrenciler için üretilir. İki satırlık örnek gönderim sütun düzenini tanımlar.
