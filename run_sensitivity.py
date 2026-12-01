"""Ek deneyler. Bu dosya bağımsız olarak da çalıştırılabilir."""
# %% 1. Aynı öğrencilerde dört girdi seçeneğinin kat dışı tahminlerini karşılaştır.
from study.data import OUTPUT, load_data
from study.experiments import METRICS
from study.presentation import present
from study.sensitivity import compare_modalities, temporal_analysis, subgroup_analysis, export_additional

kaynak_yollari, egitim_ham, test_ham, gonderim_sablonu = load_data()
model_katlari, kat_disi_tahminler = compare_modalities(egitim_ham)
model_ozeti = model_katlari.groupby("Model")[METRICS].agg(["mean", "std"])
ek_deney_sozlugu = present(globals(), {
    "kaynak_yollari": "Okunan üç yarışma dosyası.",
    "egitim_ham": "Gerçek skoru bilinen profiller.",
    "test_ham": "Tahmin edilecek profiller.",
    "gonderim_sablonu": "Gönderim sütunları.",
    "model_katlari": "Dört yaklaşım ve beş kat için ölçütler.",
    "kat_disi_tahminler": "Her satır egitim_ham ile aynı sıradadır; her sütun bir yaklaşımın tahminidir.",
    "model_ozeti": "Model bazında kat hatalarının ortalaması ve standart sapması."})

print("\nAynı doğrulama öğrencileri için ortalama mutlak hata (puan)\n",
      model_ozeti["MAE"].round(3).to_string())
# Pozitif fark, metnin tabloya eklenmesiyle doğrulama hatasının azaldığını gösterir.
metnin_mae_katkisi = model_ozeti.loc["Tabular", ("MAE", "mean")] - model_ozeti.loc["Combined", ("MAE", "mean")]
print(f"Tabloya mentor metni eklendiğinde MAE farkı (tablo − birleşik): {metnin_mae_katkisi:+.3f} puan.")

# %% 2. Testin yıl dağılımına göre hata ve zaman sıralı bağımsız doğrulama.
yil_agirliklari, yillik_mse, agirlikli_mse, secilen_model, son_yil_kontrolu = temporal_analysis(
    egitim_ham, test_ham, kat_disi_tahminler)
ek_deney_sozlugu = present(globals(), {
    "metnin_mae_katkisi": "Aynı beş katta tablo MAE eksi birleşik MAE (puan).",
    "yil_agirliklari": "Her yılın test öğrencileri içindeki payı.",
    "yillik_mse": "Yıl ve yaklaşım bazında eğitim öğrencilerinin kat dışı MSE değeri.",
    "agirlikli_mse": "Yıllık hataların testteki yıl payları ile ağırlıklı toplamı.",
    "secilen_model": "Ağırlıklı MSE değeri en düşük yaklaşım.",
    "son_yil_kontrolu": "Dört sabit yaklaşım için geçmiş yıllarla eğitim ve son yılda bağımsız doğrulama."}, previous=ek_deney_sozlugu)

print("\nTestteki yıl paylarıyla ağırlıklandırılmış doğrulama MSE'si\n",
      agirlikli_mse.sort_values().round(3).to_string())
print("\nAyrı zaman deneyi: aynı son yıl öğrencilerinde dört önceden belirlenmiş model\n",
      son_yil_kontrolu.round(3).to_string(index=False))

# %% 3. Hataların hangi öğrenci gruplarında yoğunlaştığına bak ve gönderim tablosunu oluştur.
ogrenci_hatalari, grup_hatalari, en_buyuk_hatalar = subgroup_analysis(egitim_ham, kat_disi_tahminler, secilen_model)
ek_test_tahminleri = export_additional(egitim_ham, test_ham, gonderim_sablonu, secilen_model, model_katlari, agirlikli_mse)
ek_deney_sozlugu = present(globals(), {
    "ogrenci_hatalari": "Öğrenci kimliğine göre mutlak hata, işaretli sapma ve metin kazancı.",
    "grup_hatalari": "Yıl, rol, staj çelişkisi ve skor aralığı bazında hata özetleri.",
    "en_buyuk_hatalar": "Seçilen modelin kat dışı mutlak hatası en yüksek beş eğitim öğrencisi.",
    "ek_test_tahminleri": "Ek deneyin seçtiği modelin, dosyadaki her test öğrencisi için hesapladığı skor."}, previous=ek_deney_sozlugu)
# Grup başına öğrenci sayısı tahmin hatasını yorumlamak için önemlidir.
# Bunlar gözlenen grupların betimleyici hatalarıdır; farklılıkların nedenini göstermez.
rol_hatalari = grup_hatalari.loc["rol"].sort_values("MAE", ascending=False)
print("\nHedef role göre kat dışı hata (yüksek MAE'den düşüğe)\n",
      rol_hatalari.round(3).to_string())
print("\nBaşvuru yılına göre kat dışı hata (grafiğin sayıları)\n",
      grup_hatalari.loc["yıl"].round(3).to_string())
print("Pozitif sapma yüksek tahmin, pozitif metin kazancı birleşik modelle daha küçük mutlak hata demektir.")
ek_sonuc_klasoru = OUTPUT / "05_additional_experiments"
son_yil_kontrolu.to_csv(ek_sonuc_klasoru / "temporal_holdout_metrics.csv", index=False)
grup_hatalari.to_csv(ek_sonuc_klasoru / "subgroup_errors.csv")
ek_deney_sozlugu = present(globals(), {
    "rol_hatalari": "Hedef rollere göre ortalama mutlak hata ve öğrenci sayısı.",
    "ek_sonuc_klasoru": "Zaman ve alt grup tablolarının yazıldığı dizin."}, previous=ek_deney_sozlugu)
print("\nEk deneylerin değişken rehberi\n", ek_deney_sozlugu.to_string(index=False))
