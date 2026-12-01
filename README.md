# Öğrenci kariyer başarı skorunun tahmini

**Araştırma sorusu:** Aynı Ridge regresyonunu aynı öğrenci bölümlerinde eğittiğimizde, veri temizliği ve sayısal ön işleme doğrulama hatasını ne kadar değiştiriyor? İkinci soru, Türkçe mentor değerlendirmelerinin yapılandırılmış tablo alanlarına ek bilgi sağlayıp sağlamadığıdır. Yarışmanın tanımladığı 0–100 puanlık skoru tahmin ediyoruz. Bu skorun nasıl üretildiği belgelenmediğinden gözlenen ilişkiler gelecekteki istihdamın veya nedensel etkinin kanıtı olarak yorumlanamaz.

[Proje inceleme raporu](rapor/proje-incelemesi.md) · [Çevrimdışı sınıf sunumu (PDF)](sunum/kariyer-analizi.pdf) · [Doğrulanmış toplu sonuçlar](rapor/sonuclar)

## 1. Spyder'da çalıştırma ve ekrana bakma

Bu bilgisayarda Anaconda Prompt'ta şu komutları kullanın. Başka bir bilgisayarda ikinci satırı kendi proje klasörünüzle değiştirin.

```bat
conda activate kariyer-datathon
cd /d "%USERPROFILE%\OneDrive\Desktop\Kariyer-Analizi-Spyder"
spyder --workdir . run_study.py
```

Yeni bir makinede önce proje klasöründe `conda env create -f environment.yml` çalıştırın. Kaynak CSV'leri `data/raw/` altına koyun veya `DATA_DIR` ile konumlarını belirtin. Eğitim ve test 10.000'er öğrencidir. Eğitimde 47, testte 46 sütun vardır. İki satırlık örnek gönderim dosyası sütun düzenini tanımlar. Kaggle sayfası oturum açılmadan 404 döndürüyor. Sabitlenmiş alternatifteki üç dosya yerel kaynaklarla satır sonları eşitlendiğinde birebir doğrulandı. GitHub üzerinden projeyi klonlayanlar buradan üç CSV'yi indirip `data/raw/` altına koyabilir. [Özgün yarışma](https://www.kaggle.com/competitions/datathon-2026) · [Doğrulanmış veri kopyası](https://github.com/enginakts/Datahon-2026/tree/97c132603557eb487d059fc43aa2cd1230bde4c5)

1. Ana dosyanın ilk hücresine tıklayıp **Ctrl+Enter** ile çalıştırın. Diğer hücrelerde aynı işlemi sırayla tekrarlayın. **F5** tüm dosyayı çalıştırır. Çalıştırmayı yeniden başlatırken ilk hücreden başlayın.
2. **Variable Explorer → degisken_sozlugu** tablosunu açın. Her satır, inceleyeceğiniz değişkenin adını, türünü, gerçek boyutunu ve anlamını verir. İlgili değişkene çift tıklayarak tam tabloyu açın. Konsolda her adımın başlığı, açıklaması ve önizlemesi bulunur. Örneğin `print(ilk_metnin_terimleri.to_string(index=False))` bütün terimleri gösterir.
3. Grafikler `plt.show()` ile canlı gösterilir. Konsol içinde görmek için grafik arka ucu **Inline** olmalı ve **Plots → seçenekler → Mute inline plotting** kapalı olmalıdır. Gerekirse IPython konsolunda `%matplotlib inline` çalıştırın. Düz Anaconda Prompt üzerinde IPython'ın satır içi grafik alanı bulunmaz. Kod hiçbir PNG yazmaz.
4. Ek analiz için `run_sensitivity.py` dosyasını çalıştırın. Bu dosya bağımsızdır. Kendi rehberi **ek_deney_sozlugu** adındadır. Spyder fonksiyon filtrelerini açarsanız kitaplık nesneleri de listelenebilir. İki rehber doğrudan incelenecek proje değişkenlerini listeler.

## 2. Dosya düzeni ve izlenecek sıra

| Dosya | Görev | Neden ayrı? |
|---|---|---|
| run_study.py | Ham veri → istatistik → benzerlik → temizlik → karşılaştırmalı deney | Sunumda hücre hücre ilerlemek ve sonuçları üst düzey değişkenler olarak bırakmak için. |
| run_sensitivity.py | Dört yaklaşım → yıl etkisi → alt grup hataları → test tahminleri | Mentor metninin katkısını ana ön işleme sorusundan ayrı değerlendirmek için. |
| study/data.py | Üç CSV'yi bulma, açma, kimlik, şema, hedef ve küme ayrılığı kontrolü | İki giriş dosyası da aynı kaynağı ve aynı denetimleri kullanır. |
| study/exploration.py | Sayısal özetler, dört grafik ve iki uzaklık matrisi | Pearson ve Spearman korelasyonları, dağılım grafikleri ve teknik/metinsel komşular betimsel amaçlıdır; bu analizden öğrenilen değerler doğrulama hattına aktarılmaz. |
| study/preprocessing.py | Alan temizliği, staj kuralları, medyan öğrenme, işlenmiş veri üretimi | Doldurma kararları tek yerde okunur ve iki deneyde tutarlı uygulanır. |
| study/experiments.py | Girdiler, işlem hattı, doğrulama, model seçimi ve metin örneği | Aynı veri bölümleri ve model ayarları yeniden kullanılır. |
| study/sensitivity.py | Metin/tablo karşılaştırması, zaman kontrolü ve hata ayrıştırması | Ek deneylerin matematiğini Spyder'daki sunum hücrelerinden ayırır. |
| study/presentation.py | Değişkenin kendisinden tür ve boyut okuma, sözlük üretme, konsola örnek basma | Tablo büyüklüğü değişse bile ekrandaki açıklama güncel kalır. |
| study/__init__.py, environment.yml, .gitignore | Python paketi, ortam sürümleri ve Git kapsamı | Çalıştırma ortamı yeniden kurulabilir; ham ve işlenmiş CSV'ler yerelde tutulur. |

## 3. Ham veriyi tanıma ve görselleştirme

Bir satır bir öğrenci başvurusudur. `student_id` metin olarak okunur ve modelden çıkarılır. Okuma sırasında boş hücre eksik kabul edilir. Eğitimdeki kimliklerin ve testtekilerin kendi kümelerinde benzersiz olmasını, iki kümenin kesişmemesini ve hedefin tanımlı aralığını kontrol ederiz. `sayisal_ozet` sayısal alanların dolu gözlem sayısı, ortalaması, örnek standart sapması, minimumu, çeyrekleri ve maksimumunu içerir.

Eksik yüzde = sütundaki boş hücre sayısı / ilgili kümedeki satır sayısı × 100. Kariyer rolleri için her rolün payını kendi kümesinde hesaplarız. Mentor metni uzunluğunda boşlukla ayrılan sözcükleri sayarız. Bu uzunluk sayımı ile modelin aşağıdaki sözcük ayırma kuralı farklı amaçlara hizmet eder. Histogramlar skor ve metin uzunluğu dağılımlarını, yatay çubuk grafikler rol ve eksiklik yüzdelerini gösterir. Eğitim ve test metin uzunluğu sütunlarının aynı satırında farklı öğrenciler vardır.

## 4. Öğrenci benzerliği ve standartlaştırma

Kodlama, SQL ve problem çözme puanlarının üçü de dolu eğitim öğrencileri arasından sabit tohumla (42) 12 profil seçeriz. Ölçeğin referansı, bu üç puanı bulunan bütün eğitim öğrencileridir. Her sütun için **z = (x − ortalama) / standart sapma**. StandardScaler anakütle tanımlı standart sapmayı (ddof=0) kullanır; sabit sütunda ölçek böleni 1 olur. Örneğin STU_006253 için kodlama z-puanı yaklaşık −0,343'tür: bu öğrencinin puanı referans ortalamasının yaklaşık 0,34 standart sapma altındadır.

Öklid uzaklığı = √Σ(z₁−z₂)². Manhattan uzaklığı = Σ|z₁−z₂|. Örneğin üç eksendeki farklar 3, 4 ve 0 olsa Öklid 5, Manhattan 7 olur. Her iki gerçek matriste satır ve sütun öğrenci kimliğidir. Köşegen sıfır, simetrik hücreler eşittir (kayan nokta yuvarlaması dışında). Küçük değer bu üç teknik puandaki yakınlığı gösterir. `profiller_ham` ve `profiller_z` aynı sıradadır.

## 5. Sayıları ve eksikleri nasıl ele aldık?

1. **Biçim temizliği.** Ham tablo kopyalanır. Metin ve kategorilerin baş/son boşlukları kırpılır. Sayısal alanlar sayıya dönüştürülür. Dönüşmeyen değer, sonsuzluk, negatif özellik değerleri ve yüzde 100 üzerindeki devam oranları eksik olarak işaretlenir. Bu son kural veri sözlüğündeki puan, yaş, yıl, süre ve adet alanlarının negatif olamayacağı varsayımına dayanır. Kimlikler ve hedefler için geçersiz değer hata üretir.
2. **Staj bilgisi.** Staj sayısı sıfır ve süre eksikse süreyi 0 kabul ederiz. Sürenin başlangıçta eksik olduğunu `internship_duration_unreported` ile saklarız. Sayı sıfır ve süre pozitifse kaynağın hangi alanının yanlış olduğu bilinmez; değeri korur, `internship_conflict=1` ekleriz.
3. **Doldurma.** Sayısal alanlarda medyan uç değerlerden ortalamaya göre daha az etkilenir. Staj süresi için staj sayısı pozitif ve süre bilgisi dolu eğitim öğrencilerinin medyanı kullanılır. Bu alt küme boşsa genel doldurucunun değeri kalır. Eğitimde eksikliği görülen sayısal sütunlara ikili eksiklik göstergesi eklenir. Eksik kategori ve işlenmiş mentor metinleri sabit `(unknown)` belirtecini alır.
4. **Doldurma ile ölçekleme ayrı işlemlerdir.** `egitim_islenmis` ve `test_islenmis` okunabilir özgün birimlerde kalır. Modelin ikinci deney kolunda, doldurulmuş sayısal değişkenler ve sayısal göstergeler Ridge'e girmeden önce **StandardScaler** ile z-puanına çevrilir. Örneğin bir ölçüm değeri 80, eğitim ortalaması 70, standart sapması 5 ise modele 2 girer. Bu adım, L2 cezasının yalnızca birim farkları nedeniyle bazı katsayıları daha ağır etkilemesini azaltır.
5. **Veri sızıntısı kontrolü.** Teslim CSV'lerinin doldurucusu tüm eğitim verisinden öğrenilir. Çapraz doğrulama ham tablodan başlar. Her katın medyanı, ölçeği, kategori listesi ve kelime sözlüğü yalnızca o kattaki eğitim satırlarından öğrenilir. Doğrulama ve test satırlarında öğrenilmiş dönüşüm uygulanır.

`kalite_karsilastirmasi` tablosunda eğitimde 6.242 ve testte 6.141 eksik hücrenin doldurulduğunu, staj çelişkisi işaretlenen öğrenci sayılarının sırasıyla 1.429 ve 1.412 olduğunu görebilirsiniz. Eksiksiz hücre sayısındaki artış, doldurulan her değerin gerçekte doğru olduğunun kanıtı değildir.

## 6. Mentor metni modele nasıl giriyor?

**Amaç:** Metni, öğrencinin skoruyla ilişkisi eğitimde ölçülebilecek sayısal bir vektöre dönüştürmek. Yöntem TF–IDF'dir. Modelin dil bilgisi veya duygu anlayışı olduğu varsayılmaz.

1. Her öğrencinin `mentor_feedback_text` alanı bir belgedir. Scikit-learn'in varsayılan sözcük çözümleyicisi metni küçük harfe çevirir ve en az iki sözcük karakterinden oluşan parçaları alır. Bu, dile özel Türkçe küçük harf veya kök bulma işlemi değildir. Noktalama ayraç görevi görür. Stop-word listesi, çeviri, kök bulma ve hazır dil modeli kullanılmaz.
2. `ngram_range=(1,2)` tek sözcükleri ve komşu ikilileri üretir. Örneğin “SQL becerisi” ifadesi, sözlük koşulunu sağlayan `sql`, `becerisi` ve `sql becerisi` özelliklerini oluşturabilir. `min_df=3` bir terimin o eğitim bölümünde en az üç **farklı belgede** geçmesini ister.
3. TF terimin o belgede kaç kez geçtiğidir. Varsayılan yumuşatılmış **IDF = ln((1+N)/(1+df)) + 1**. N eğitim belgesi sayısı, df terimi içeren eğitim belgesi sayısıdır. Sık tekrarlanan genel terimlerin IDF'si daha düşüktür.
4. Her terim için TF × IDF hesaplanır. Belge vektörü kendi L2 normuna bölünür. Böylece metin uzunluğu tek başına vektör büyüklüğünü belirlemez. Testteki yeni bir terim, eğitimde oluşan sözlüğe eklenmez.
5. **Gerçek örnek:** `ilk_mentor_metni` ile `ilk_metnin_terimleri` tablolarını birlikte açın. İlk öğrencinin metninde “sql becerisi” için son modelin IDF değeri yaklaşık **7,813**, belge içindeki normalize TF–IDF değeri **0,227**. Bu ağırlık terimin metindeki temsilidir. Skora yapacağı katkının yönünü ve büyüklüğünü **öğrenilmiş Ridge katsayısı** belirler. Örneğin “gelişim gösterse” yüksek TF–IDF alabilir; bundan tek başına öğrencinin yüksek bir skor alacağı sonucu çıkmaz.

## 7. Regresyon deneyinin tasarımı

Beş kategorik sütun (bölüm, üniversite seviyesi, hedef rol, hobi, tercih edilen sosyal medya) one-hot kodlanır. Öğrencinin kategorisine karşılık gelen sütun 1 olur. Eğitimde görülmemiş kategori için o alanın kodları sıfır kalır. Sayısal sütunlar, bu kategori sütunları ve seyrek metin vektörü tek özellik uzayına eklenir.

Ridge, **Σ(y−ŷ)² + αΣβ²** ifadesini küçülten katsayıları öğrenir. Burada α=5, çözücü lsqr, tolerans 0,00001'dir. Katsayı cezası çok sayıda ilişkili sözcük ve özellik varken aşırı büyük katsayıları sınırlar. Her iki deney aynı rastgele karıştırılmış beş katı (seed=42) ve aynı modeli kullanır. On bin öğrencilik eğitimde her turda 8.000 öğrenci öğrenme, 2.000 öğrenci doğrulama için kullanılır. Tahminler çıktı aralığı olan 0–100'e kırpılır.

| Deney | Sayısal işlem | Ortak işlemler |
|---|---|---|
| I – Asgari kodlama | Ridge'in sonlu sayı gereksinimi için eksik sayıları sabit 0 ile doldurma; ölçekleme yok | Kimliği ve hedefi girdiden çıkarma, kategori kodlama, mentor TF–IDF ve Ridge |
| II – Ön işleme | Alan kuralları, staj göstergeleri, eğitim medyanı, eksiklik göstergeleri, z-puanı | Aynı katlar ve aynı regresyon ayarları |

**MSE** kare hataların ortalamasıdır; büyük sapmaları daha ağır cezalandırır. **RMSE** bunun kareköküdür ve skor puanı birimindedir. **MAE** mutlak hataların ortalamasıdır; “kaç puan yanıldık?” sorusuna doğrudan cevap verir. **R² = 1 − Σ(y−ŷ)² / Σ(y−ȳ)²**, gözlenen değişkenliğe göre uyumu ölçer. İlk üçünde düşük, R²'de yüksek değer tercih edilir. Kat bazındaki değerler `kat_sonuclari` içinde, bunların aritmetik ortalamaları `deney_ozeti` içindedir.

| Beş kat ortalaması | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| I | 87,6418 | 9,3602 | 7,0605 | 0,6199 |
| II | 86,9279 | 9,3219 | 7,0177 | 0,6230 |

MAE yaklaşık **0,043 puan** azaldı. Bu küçük fark, tüm ön işleme paketine aittir. Tek bir adımın etkisini ayırmak için diğer adımları sabit tutan ek deney gerekir. Test etiketleri bilinmediğinden test başarısı raporlanamaz. Ana deney en düşük ortalama RMSE'li kolu tüm eğitimle yeniden eğitir.

## 8. Ek deney ve hata analizi

`Mean` eğitim skorlarının ortalamasını verir. `Text` yalnız metni, `Tabular` sayısal ve kategorik alanları, `Combined` her ikisini kullanır. `kat_disi_tahminler` içindeki her hücre o öğrenciyi öğrenme sırasında görmemiş bir modelden gelir. `model_ozeti` katlar arası yayılımı da gösterir.

`yil_agirliklari` her başvuru yılının **testteki payıdır**. `yillik_mse` ise gerçek etiketleri olan eğitim öğrencilerinden hesaplanır. Bir yaklaşım için yıl ağırlıklı MSE = Σ(testteki yıl payı × o yılın kat dışı MSE'si). Bu çalıştırmada tablo modelinde **107,755**, birleşik modelde **100,949**, metin modelinde **173,097**, ortalama referansında **266,646** bulundu. Bu ölçüt ana deneyin eşit kat ağırlıklı ortalamasından farklı bir soruya cevap verir.

Zaman kontrolünde dört yaklaşım önceden sabitlenir. Hepsi yalnız eski yıllarda eğitilir ve aynı son yıl öğrencilerinde değerlendirilir. `son_yil_kontrolu` dört satır içerir. Rastgele katlardaki yıl ağırlıklı model seçimi bu karşılaştırmayı yönlendirmez. Son yıl yalnız tek zaman dilimidir; sonraki yıllar için kesin başarı güvencesi vermez. `ogrenci_hatalari` içinde sapma = tahmin − gerçek. Pozitif sapma yüksek tahmin demektir. Metin kazancı = tablonun mutlak hatası − birleşik modelin mutlak hatası. Pozitif değer o öğrenci için metinle hatanın küçüldüğünü gösterir. `grup_hatalari` yıl, rol, staj çelişkisi ve gerçek skor aralığına göre özet verir. Grup büyüklüğü `adet` sütunundadır. `en_buyuk_hatalar` inceleme için beş kaynak kimliğini gösterir.

## 9. Sunum akışı ve teslim

1. **Veriyi göster:** İlk hücrede `egitim_ham` ve `test_ham` açın. Hedefin yalnız eğitimde olduğunu ve kimliği neden modelden çıkardığınızı anlatın.
2. **Sorunu göster:** `eksik_yuzdeleri` ile staj süresini bulun. `kalite_karsilastirmasi` ile eksik hücre ve çelişkili kayıt arasındaki farkı anlatın.
3. **Yöntemi göster:** `profiller_ham` ile `profiller_z` içinde aynı öğrenciye bakın. Sonra `ilk_mentor_metni` ile `ilk_metnin_terimleri` üzerinden tek bir sözcük çiftini izleyin.
4. **Sonucu göster:** `deney_ozeti` ile ortalama hatadaki değişimi, `agirlikli_mse` ile metnin tabloya ek katkısını açıklayın. Öğrenci bazında örnek istenirse `en_buyuk_hatalar` tablosunu açın.
5. **Sınırı belirt:** Veri setindeki gözlemler üzerinden tahmin yapıyoruz. Eksik değerlerin gerçek karşılıkları ve test skorları bilinmiyor. Öğrenci katkı beyanı, seçimin ders sorumlusuyla teyidi ve sınıf sunumu ekip tarafından tamamlanır.

CSV teslimleri sırasıyla `results/01_data_understanding/`, `02_similarity/`, `03_preprocessing/`, `04_experimental_comparison/` ve `05_additional_experiments/` altında tutulur. Ana deney ve ek deney kendi seçim ölçütleriyle ayrı gönderim üretir. Grafikler çalıştırma sırasında yeniden çizilir. PDF'deki veri tanıma, görselleştirme, uzaklık, temizlik, dönüşüm, iki deney ve karşılaştırma başlıkları yukarıdaki akışla izlenebilir. Skor aralıkları yalnızca hata incelemesinde kullanılır. PCA, yumuşatma veya bir dış veri kaynağıyla birleştirme bu çalışmada uygulanmamıştır.


## 10. Teslimi tekrar üretme

Proje kökünde etkin Conda ortamıyla sırayla çalıştırın:

```bat
python -m unittest discover -s tests -v
python run_study.py
python run_sensitivity.py
python -m sunum.uret
```

Sunum üreticisi iki analizdeki gerçek sonuç dosyalarını okur. Teslim PDF'si ve toplu istatistikler branch'te yer alır. Ham dosyalar, satır bazında işlenmiş veriler, öğrenciye ait örnekler ve gönderim dosyaları yerelde tutulur. Resmî ders teslimine orijinal ve işlenmiş CSV'leri yerel klasörlerden ekleyin. Eğitim ve tahmin süresi bilgisayara göre değişir; sabit bir başarı ölçütü olarak kullanmayın.

## 11. Variable Explorer sözlüğü

### run_study.py

| Değişken | Anlamı |
|---|---|
| `kaynak_yollari` | Eğitim, test ve örnek gönderim CSV yolları. |
| `egitim_ham` | Eğitim öğrencileri ve bilinen başarı skorları. |
| `test_ham` | Tahmin üretilecek öğrencilerin ham özellikleri. |
| `gonderim_sablonu` | Örnek sütun düzeni; satır sayısı teslim boyutunu belirlemez. |
| `sayisal_ozet` | Merkez, yayılım, çarpıklık, IQR sınırı dışındaki kayıtlar ve hedefle korelasyon. |
| `eksik_yuzdeleri` | Her alanın kendi kümesindeki eksiklik yüzdesi. |
| `rol_yuzdeleri` | Hedeflenen kariyer rollerinin her kümedeki yüzdesi. |
| `metin_uzunluklari` | Boşlukla ayrılan sözcük sayısı. İki sütun farklı öğrenci kümeleridir. |
| `profiller_ham` | Üç teknik puanı bilinen öğrencilerden seçilmiş örnek. |
| `mentor_kosinus_benzerligi` | Örnek metinlerin betimsel TF–IDF kosinüs benzerliği. |
| `komsu_karsilastirmasi` | 12 öğrenci arasında üç ölçütün seçtiği en yakın komşular. |
| `profiller_z` | Aynı puanların tam eğitim referansına göre z değerleri. |
| `oklid_uzakligi` | Kareli farklar toplamının karekökü. Küçük değer daha yakın profil. |
| `manhattan_uzakligi` | Mutlak koordinat farklarının toplamı. |
| `kalite_karsilastirmasi` | Satır, eksik hücre ve işaretli staj çelişkisi sayıları. |
| `egitim_islenmis` | Temizlik ve doldurma sonrası, ölçekleme öncesi eğitim tablosu. |
| `test_islenmis` | Eğitimde öğrenilen değerlerle doldurulmuş test tablosu. |
| `doldurma_degerleri` | Teslim CSV'leri için eğitimden öğrenilen sayısal doldurma sabitleri. |
| `kat_sonuclari` | Her deney ve doğrulama bölümü için dört ölçüt. |
| `deney_ozeti` | Deney başına beş doğrulama bölümünün ortalaması. |
| `test_tahminleri` | En düşük ortalama RMSE ile seçilen modelin test tahminleri. |
| `ilk_mentor_metni` | İlk eğitim öğrencisinin özgün mentor değerlendirmesi. |
| `ilk_metnin_terimleri` | Bu metnin seçilen son modeldeki terimleri, IDF ve TF–IDF ağırlıkları. |

### run_sensitivity.py

| Değişken | Anlamı |
|---|---|
| `kaynak_yollari` | Okunan üç yarışma dosyası. |
| `egitim_ham` | Gerçek skoru bilinen profiller. |
| `test_ham` | Tahmin edilecek profiller. |
| `gonderim_sablonu` | Gönderim sütunları. |
| `model_katlari` | Dört yaklaşım ve beş kat için ölçütler. |
| `kat_disi_tahminler` | Her satır egitim_ham ile aynı sıradadır; her sütun bir yaklaşımın tahminidir. |
| `model_ozeti` | Model bazında kat hatalarının ortalaması ve standart sapması. |
| `metnin_mae_katkisi` | Aynı beş katta tablo MAE eksi birleşik MAE (puan). |
| `yil_agirliklari` | Her yılın test öğrencileri içindeki payı. |
| `yillik_mse` | Yıl ve yaklaşım bazında eğitim öğrencilerinin kat dışı MSE değeri. |
| `agirlikli_mse` | Yıllık hataların testteki yıl payları ile ağırlıklı toplamı. |
| `secilen_model` | Ağırlıklı MSE değeri en düşük yaklaşım. |
| `son_yil_kontrolu` | Dört sabit yaklaşım için geçmiş yıllarla eğitim ve son yılda bağımsız doğrulama. |
| `ogrenci_hatalari` | Öğrenci kimliğine göre mutlak hata, işaretli sapma ve metin kazancı. |
| `grup_hatalari` | Yıl, rol, staj çelişkisi ve skor aralığı bazında hata özetleri. |
| `en_buyuk_hatalar` | Seçilen modelin kat dışı mutlak hatası en yüksek beş eğitim öğrencisi. |
| `ek_test_tahminleri` | Ek deneyin seçtiği modelin, dosyadaki her test öğrencisi için hesapladığı skor. |
| `rol_hatalari` | Hedef rollere göre ortalama mutlak hata ve öğrenci sayısı. |
| `ek_sonuc_klasoru` | Zaman ve alt grup tablolarının yazıldığı dizin. |
