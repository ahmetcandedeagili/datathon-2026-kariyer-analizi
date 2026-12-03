"""Ana deney. Spyder'da hücreleri sırayla çalıştırın."""
# %% 1. Kaynakları doğrula; ham tabloları, istatistikleri ve dağılımları incele.
from study.data import load_data
from study.exploration import summarize, compare_profiles, profile_evidence
from study.preprocessing import export_processed
from study.experiments import evaluate
from study.presentation import present

kaynak_yollari, egitim_ham, test_ham, gonderim_sablonu = load_data()
# Variable Explorer'da elle incelemek için ham eğitim tablosunun bağımsız kopyası.
veri_on_isleme_oncesi = egitim_ham.copy()
sayisal_ozet, eksik_yuzdeleri, rol_yuzdeleri, metin_uzunluklari = summarize(egitim_ham, test_ham)
degisken_sozlugu = present(globals(), {
    "kaynak_yollari": "Eğitim, test ve örnek gönderim CSV yolları.",
    "egitim_ham": "Eğitim öğrencileri ve bilinen başarı skorları.",
    "test_ham": "Tahmin üretilecek öğrencilerin ham özellikleri.",
    "gonderim_sablonu": "Örnek sütun düzeni; satır sayısı teslim boyutunu belirlemez.",
    "sayisal_ozet": "Merkez, yayılım, çarpıklık, IQR sınırı dışındaki kayıtlar ve hedefle korelasyon.",
    "eksik_yuzdeleri": "Her alanın kendi kümesindeki eksiklik yüzdesi.",
    "rol_yuzdeleri": "Hedeflenen kariyer rollerinin her kümedeki yüzdesi.",
    "metin_uzunluklari": "Boşlukla ayrılan sözcük sayısı. İki sütun farklı öğrenci kümeleridir."})

# Grafiklerin sayısal karşılıkları, grafikleri açmadan da konsolda okunabilir.
print("\nEksik hücresi olan alanlar (%)\n", eksik_yuzdeleri.loc[eksik_yuzdeleri.max(axis=1) > 0].round(2))
print("\nHedef rol dağılımı (%)\n", rol_yuzdeleri.round(2))
print("\nMentor metinlerinin sözcük sayısı\n", metin_uzunluklari.describe().round(2))
print("\nHedef skor dağılımı\n", egitim_ham.career_success_score.describe().round(2))

# %% 2. Aynı 12 profilin ham ve standart puanlarını iki uzaklık tanımıyla karşılaştır.
profiller_ham, profiller_z, oklid_uzakligi, manhattan_uzakligi = compare_profiles(egitim_ham)
# Aynı öğrencilerde teknik yakınlık ile mentor metnindeki sözcük benzerliğini ayırırız.
mentor_kosinus_benzerligi, komsu_karsilastirmasi = profile_evidence(
    egitim_ham, profiller_z, oklid_uzakligi, manhattan_uzakligi)
degisken_sozlugu = present(globals(), {
    "profiller_ham": "Üç teknik puanı bilinen öğrencilerden seçilmiş örnek.",
    "mentor_kosinus_benzerligi": "Örnek metinlerin betimsel TF–IDF kosinüs benzerliği.",
    "komsu_karsilastirmasi": "12 öğrenci arasında üç ölçütün seçtiği en yakın komşular.",
    "profiller_z": "Aynı puanların tam eğitim referansına göre z değerleri.",
    "oklid_uzakligi": "Kareli farklar toplamının karekökü. Küçük değer daha yakın profil.",
    "manhattan_uzakligi": "Mutlak koordinat farklarının toplamı."}, previous=degisken_sozlugu)

# %% 3. Ham ve işlenmiş verileri ayrı tut; kullanılan doldurma değerlerini göster.
kalite_karsilastirmasi, egitim_islenmis, test_islenmis, doldurma_degerleri = export_processed(egitim_ham, test_ham)
# Aynı öğrencileri student_id üzerinden karşılaştırın; değerler özgün birimlerindedir.
veri_on_isleme_sonrasi = egitim_islenmis.copy()
degisken_sozlugu = present(globals(), {
    "kalite_karsilastirmasi": "Satır, eksik hücre ve işaretli staj çelişkisi sayıları.",
    "egitim_islenmis": "Temizlik ve doldurma sonrası, ölçekleme öncesi eğitim tablosu.",
    "test_islenmis": "Eğitimde öğrenilen değerlerle doldurulmuş test tablosu.",
    "doldurma_degerleri": "Alan bazında yöntem ve eğitim parametresi; satıra özel tahminlerde tek sabit yok."}, previous=degisken_sozlugu)

# %% 4. İki deneyin doğrulama hatalarını, ilk mentor metnini ve modelin terimlerini yan yana incele.
kat_sonuclari, deney_ozeti, test_tahminleri, ilk_metnin_terimleri, sutun_agirliklari = evaluate(
    egitim_ham, test_ham, gonderim_sablonu, include_weights=True)
# Her ham sütun tek satırdır. Kimlik ve hedef modele girmediğinden ağırlıkları boştur.
ilk_mentor_metni = egitim_ham["mentor_feedback_text"].iloc[0]
degisken_sozlugu = present(globals(), {
    "kat_sonuclari": "Her deney ve doğrulama bölümü için dört ölçüt.",
    "deney_ozeti": "Deney başına beş doğrulama bölümünün ortalaması.",
    "test_tahminleri": "En düşük ortalama MSE ile seçilen modelin test tahminleri.",
    "sutun_agirliklari": "Her ham sütun karıştırıldığında doğrulama MAE farkı (puan); ilk kat, üç tekrar.",
    "ilk_mentor_metni": "İlk eğitim öğrencisinin özgün mentor değerlendirmesi.",
    "ilk_metnin_terimleri": "Bu metnin seçilen son modeldeki terimleri, IDF ve TF–IDF ağırlıkları."}, previous=degisken_sozlugu)
print("\nVariable Explorer rehberi\n", degisken_sozlugu.to_string(index=False))

# %% 5. Mentor sözlüğünü, öğrenci bazında sayımları ve aynı katlardaki özellik deneylerini incele.
from study.mentor_analysis import analyze_mentor

mentor_analizi = analyze_mentor(egitim_ham)
mentor_duygu_tablosu = mentor_analizi["mentor_rows"]
sayisal_korelasyonlar = mentor_analizi["numeric_correlations"]
mentor_terim_korelasyonlari = mentor_analizi["term_correlations"]
nlp_kat_sonuclari = mentor_analizi["ablation_folds"]
nlp_deney_ozeti = mentor_analizi["ablation_summary"]
degisken_sozlugu = present(globals(), {
    "mentor_duygu_tablosu": "Her öğrenci için mentor yorumu ve sözlük göstergeleri.",
    "sayisal_korelasyonlar": "Sayısal sütunların hedefle betimsel Pearson ilişkileri.",
    "mentor_terim_korelasyonlari": "TF–IDF terimlerinin eğitim hedefiyle betimsel ilişkisi.",
    "nlp_kat_sonuclari": "Özellik seçeneklerinin aynı doğrulama katlarındaki sonuçları.",
    "nlp_deney_ozeti": "Sözlük, rol farkı ve terim seçimi için beş kat ortalama hataları."
}, previous=degisken_sozlugu)
