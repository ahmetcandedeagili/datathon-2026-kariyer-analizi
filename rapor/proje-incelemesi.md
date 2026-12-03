# Kariyer skoru tahmini · yöntem ve kanıt

## Veriyi tanıma

Her satır bir öğrenci başvurusudur. Denetim, eğitim ve test satırlarının benzersiz kimliklerini ve beklenen sütunlarını kontrol eder. Başarı skoru yalnız eğitimde bulunur. Eğitimdeki dağılım, gözlem sayıları, eksikler, Pearson ve Spearman ilişkileri ilk hücrede incelenebilir. Örneğin proje kalite puanı ile hedef arasındaki Pearson korelasyonu 0,541'dir. [Betimsel analiz](../study/exploration.py)

## Benzerlik, temizlik ve dönüşüm

Aynı 12 öğrencinin kodlama, SQL ve problem çözme z-puanlarında Öklid ve Manhattan uzaklığı, mentor yorumlarında kosinüs benzerliği hesaplanır. Kaynak kayıtlar korunur. Staj ve GitHub oranları, repo grupları, HR ve LinkedIn için yardımcı Ridge modelleri yalnız eğitim bölümünden öğrenilir. Yedi alanın eksik gözlemleri ve staj sayısı ile süre arasındaki tutarsızlıklar Variable Explorer'da öğrenci üzerinden incelenebilir. [Hücre bazlı yöntemler](../README.md) · [Alan ve kalite denetimleri](../results/03_preprocessing/field_quality.csv)

## Duygu ve terimlere ilişkin varsayımlar

Tüm etiketli öğrencilerde duygu puanı ile hedefin ilişkisi **r = 0,398** bulundu. İşlenmiş sayısal girdiler arasındaki mutlak korelasyon sıralamasında proje kalitesinden sonra ikinci sıradadır. “Ancak” 5.831 yorumda geçti. TF–IDF ağırlığı ile hedef arasındaki **r = −0,243**, yalnız görülüp görülmemesine göre **r = −0,241**. Seçilen 100 terim arasında ağırlığa göre en negatif ilişkiyi verdi. Potansiyel ifade sayısında **r = +0,016** bulundu. Bu sözlüğün potansiyel sayımı, öğrencilerin skorlarını doğrusal olarak çok az ayırıyor. Bunlar eğitim verisinin betimsel ilişkileridir. [Sayısal alanlar](../results/06_mentor_analysis/numeric_correlations.csv) · [Terimler](../results/06_mentor_analysis/term_correlations.csv)

## Aynı doğrulama öğrencilerinde sonuç

Ana karşılaştırmada karıştırılmış 5 kat, sabit tohum 42 ve Ridge α=5 kullanıldı. Eğitim ve doğrulama katları bütün deneylerde ortaktır. MSE kare puan, RMSE ve MAE puan cinsindendir.

| Ön işlenmiş tabloda mentor ve rol özellikleri | Ortalama MSE |
|---|---:|
| Önceki sözcük TF–IDF yaklaşımı | 86,357 |
| Türkçe ön işleme ve seçilmiş 100 terim | 87,355 |
| 100 terim + duygu | 86,822 |
| 100 terim + rol | 86,709 |
| **100 terim + duygu + rol** | **86,202** |
| Önceki sözcük TF–IDF yaklaşımı + duygu + rol | 85,575 |

100 terimlik yöntemde duygu ve rol özellikleri birlikte ortalama MSE'yi 1,154 azalttı. Önceki sözcük yaklaşımı ile birlikte kullanılan duygu ve rol özellikleri de ek karşılaştırmaya alındı. Sayı ve yöntem tercihlerinin tahmin için sonuçları, tablo üzerinden tartışılabilir. Ana deneyde ön işlenmiş tam modelin hem MSE'si hem de MAE'si asgari kodlama kolundan düşüktür. İki ana kolun toplam farkı tek bir özelliğe atfedilemez. [Aynı katlarda özellik deneyi](../results/06_mentor_analysis/ablation_folds.csv) · [Ana deney](../results/04_experimental_comparison/mean_metrics.csv)

## Yorumlama ve teslim

“Yüksek” veya “ancak” belirli bir öğrencinin gerçek skorunu belirlemez. Sabit sözlük bağlamın bir kısmını kaçırabilir. `mentor_duygu_tablosu` içinde yorumu ve sayımları açarak etkisini öğrenci üzerinde inceleyebilirsiniz. Test skorları gizli olduğundan doğrulama hatası raporlanır. Ek deney, hedef rollere, skor aralıklarına ve staj çelişki durumuna göre kat dışı hatayı ve her grubun büyüklüğünü verir. Görev paylaşımı ve sınıfta sorulara verilecek yanıtlar ekip üyelerinin kendi katkılarıyla tamamlanır. [Alt grup hataları](../results/05_additional_experiments/subgroup_errors.csv) · [Sunum planı](sunum-sayfa-plani.md)
