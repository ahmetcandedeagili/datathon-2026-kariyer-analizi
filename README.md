# Öğrenci profilleri ve kariyer başarısı

[Analiz defterini görüntüle](01_veriyi_tanima.ipynb)

Bu veri madenciliği projesi, öğrencilerin akademik geçmişi, teknik becerileri ve mentor değerlendirmeleriyle 0–100 aralığındaki kariyer başarı skoru arasındaki ilişkiyi inceler. İlk adımda 10.000 eğitim ve 10.000 test kaydı üzerinden veri yapısını, dağılımları ve temizleme gerektiren kayıtları inceliyoruz.

## İlk bulgular

Yedi alanda eksik değer var. En az bir alanı eksik öğrencilerin oranı eğitimde **%42,94**, testte **%42,19**. En sık eksik olan alan toplam staj süresi. Eğitimde 296 öğrenci staj yaptığını bildirdiği hâlde süre alanı boş. Başka 1.429 öğrencide ise staj sayısı sıfırken süre pozitif. Bu iki grubun ayrı değerlendirilmesi gerekiyor.

![Eğitim ve test kümelerindeki yedi alanın eksik değer yüzdeleri](figures/eksik-degerler.png)

Her iki kümede de en yaygın hedef rol Backend Developer. AI Engineer rolünün payı eğitimde **%8,27**, testte **%11,71**. Bu fark, modelleme aşamasında doğrulama sonuçlarına rol bazında da bakmak için bir gerekçe sağlıyor.

![Her hedef rolün eğitim ve test kümelerindeki öğrenci yüzdesi](figures/hedef-roller.png)

Defter ayrıca hedef skorların ve mentor metin uzunluklarının dağılımını gösterir. Eğitim skorunun medyanı **77,81**. Her iki kümede de mentor metinlerinin ortanca uzunluğu **33 sözcük**.

## Anaconda Prompt ile çalıştırma

Projeyi ilk kez indirirken Anaconda Prompt'ta aşağıdaki komutları çalıştırın.

```bat
git clone https://github.com/ahmetcandedeagili/datathon-2026-kariyer-analizi.git
cd datathon-2026-kariyer-analizi
conda env create -f environment.yml
conda activate kariyer-datathon
python -m ipykernel install --user --name kariyer-datathon --display-name "Python (kariyer-datathon)"
jupyter notebook 01_veriyi_tanima.ipynb
```

Sonraki açılışlarda proje klasöründe `conda activate kariyer-datathon` ve `jupyter notebook 01_veriyi_tanima.ipynb` komutları yeterlidir. Jupyter'da **Run → Run All Cells** ile analizi yeniden üretebilirsiniz.

### Yarışma verisine erişim

`train.csv`, `test_x.csv` (veya `test.csv`) ve `sample_submission.csv` dosyalarını projenin `data/` klasörüne koyabilirsiniz. Defter, KaggleHub önbelleğindeki kopyayı da bulur. Yerel kopya yoksa `kagglehub.competition_download("datathon-2026")` çağrısını kullanır. İndirme için yarışmaya erişebilen bir Kaggle hesabı gerekebilir. [Kaggle veri sayfası](https://www.kaggle.com/competitions/datathon-2026/data)

GitHub önizlemesinde toplu sonuçlar yer alır. Defteri kendi verinizle çalıştırdığınızda örnek öğrenci satırlarını ve mentor metinlerini de görebilirsiniz.
