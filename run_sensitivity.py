"""Spyder ile beş katlı girdi karşılaştırması ve kat dışı tahminlerin hata analizi."""

# %% 1. Dört yaklaşımı aynı eğitim öğrencileriyle ve aynı beş katla değerlendir.
from study.data import OUTPUT, load_data
from study.experiments import METRICS
from study.presentation import present
from study.sensitivity import compare_modalities, subgroup_analysis

egitim_ham = load_data()[1]
model_katlari, kat_disi_tahminler = compare_modalities(egitim_ham)
model_ozeti = model_katlari.groupby("Model")[METRICS].agg(["mean", "std"])
secilen_model = model_ozeti[("MSE", "mean")].idxmin()

# Pozitif fark mentor yorumunun eklenmesiyle tahmin hatasının azaldığını gösterir.
metnin_mse_katkisi = model_ozeti.loc["Tabular", ("MSE", "mean")] - model_ozeti.loc["Combined", ("MSE", "mean")]
ek_deney_sozlugu = present(globals(), {
    "egitim_ham": "Başarı skoru bilinen öğrencilerin özgün kayıtları.",
    "model_katlari": "Her girdi grubunun beş kattaki ölçütleri ve süreleri.",
    "kat_disi_tahminler": "Satırlar eğitim öğrencileri, sütunlar dört yaklaşım. Her tahmin öğrenciyi eğitimde görmeyen modelden gelir.",
    "model_ozeti": "Yaklaşım başına kat ölçütlerinin ortalaması ve standart sapması.",
    "secilen_model": "Hata incelemesi için beş kat ortalama MSE'si en düşük yaklaşım.",
    "metnin_mse_katkisi": "Tablo modelinin ortalama MSE'sinden birleşik modelin ortalama MSE'si çıkarılır."})
print("\nBeş katın sonuçları\n", model_ozeti.round(3).to_string())
print(f"Mentor yorumunu ekleyince MSE farkı (tablo − birleşik) {metnin_mse_katkisi:+.3f}")

# %% 2. Kat dışı tahminlerde en büyük hataları ve roller arasındaki farkı incele.
ogrenci_hatalari, grup_hatalari, en_buyuk_hatalar = subgroup_analysis(
    egitim_ham, kat_disi_tahminler, secilen_model)
rol_hatalari = grup_hatalari.loc["rol"].sort_values("MAE", ascending=False)

# Kat ve grup sonuçları yeniden üretilebilir. Ana deney test tahminini ayrıca yazar.
ek_sonuc_klasoru = OUTPUT / "05_additional_experiments"
ek_sonuc_klasoru.mkdir(parents=True, exist_ok=True)
model_katlari.to_csv(ek_sonuc_klasoru / "ablation_metrics.csv", index=False)
grup_hatalari.to_csv(ek_sonuc_klasoru / "subgroup_errors.csv")
ek_deney_sozlugu = present(globals(), {
    "ogrenci_hatalari": "Öğrenci kimliğine göre mutlak hata, işaretli sapma ve metnin katkısı.",
    "grup_hatalari": "Hedef rol, staj çelişkisi ve skor aralığına göre hata ve öğrenci sayısı.",
    "en_buyuk_hatalar": "İncelenen yaklaşımın mutlak hatası en yüksek beş eğitim öğrencisi.",
    "rol_hatalari": "Hedef rollere göre MAE ve gözlem sayısı.",
    "ek_sonuc_klasoru": "Kat ve alt grup tablolarının yazıldığı dizin."}, previous=ek_deney_sozlugu)
print("\nHedef role göre kat dışı hata\n", rol_hatalari.round(3).to_string())
print("\nEk deneylerin değişken rehberi\n", ek_deney_sozlugu.to_string(index=False))
