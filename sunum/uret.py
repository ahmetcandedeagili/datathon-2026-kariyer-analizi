"""Kök dizinde python -m sunum.uret ile güncel sonuçlardan vektörel PDF sunumu üret."""
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from study.data import OUTPUT, ROOT, TARGET, load_data

INK, TEAL, OCHRE = "#18343c", "#146c64", "#a64e2a"
PAPER, GRID = "#fbfaf6", "#d6ddda"
AUTHORS = ("Mustafa Can", "Ahmet Can Dedeagili")
MODELS = {"Mean": "Ortalama", "Text": "Metin", "Tabular": "Tablo", "Combined": "Tablo + metin"}
SOURCES = {
    "Kaggle · Datathon 2026": "https://www.kaggle.com/competitions/datathon-2026",
    "GitHub · veri dosyalarının doğrulanmış kopyası":
        "https://github.com/enginakts/Datahon-2026/tree/97c132603557eb487d059fc43aa2cd1230bde4c5",
    "scikit-learn · Ridge regresyonu":
        "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html",
    "scikit-learn · TF–IDF":
        "https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html",
}


def tr(value, decimals=0):
    """Slaytlardaki sayılarda Türkçe ondalık ve binlik ayraçlarını kullan."""
    return f"{value:,.{decimals}f}".translate(str.maketrans({",": ".", ".": ","}))


def page(section, title):
    fig = plt.figure(figsize=(13.33, 7.5), facecolor=PAPER)
    fig.text(.065, .92, section, color=TEAL, fontsize=13, weight="bold")
    fig.text(.065, .822, title, color=INK, fontsize=27, weight="bold")
    return fig


def note(fig, x, y, heading, body, width=46):
    fig.text(x, y, heading, va="top", fontsize=18, color=TEAL, weight="bold")
    fig.text(x, y-.065, fill(body, width), va="top", fontsize=15, linespacing=1.35, color=INK)


def chart(fig, position):
    ax = fig.add_axes(position, facecolor="none")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=11)
    return ax


def finish(pdf, fig, source):
    fig.text(.065, .042, source, fontsize=10.5, color="#496166")
    fig.text(.935, .042, str(pdf.get_pagecount()+1), ha="right", color=TEAL)
    pdf.savefig(fig)
    plt.close(fig)


def cover(pdf):
    fig = page("Veri Madenciliği  /  2026–2027 Güz", "Öğrenci profillerinden kariyer başarı skoruna")
    note(fig, .065, .67, "Araştırma sorusu",
         "Aynı Ridge modeliyle aynı öğrencileri değerlendirdiğimizde ön işleme, tahmin hatasını ne kadar değiştiriyor?", 67)
    fig.text(.065, .36, "  ·  ".join(AUTHORS), fontsize=21, color=INK)
    fig.text(.065, .26, "BTK Akademi Datathon 2026  /  Regresyon", fontsize=15, color=TEAL)
    finish(pdf, fig, "Bandırma Onyedi Eylül Üniversitesi  ·  Bilgisayar Mühendisliği")


def dataset(pdf, train, test):
    scores = train[TARGET]
    fig = page("Veri ve hedef", "Her satır bir öğrenci profilini temsil ediyor")
    ax = chart(fig, [.10, .22, .43, .48])
    ax.hist(scores, bins=np.arange(0, 101, 5), color=TEAL, edgecolor="white")
    ax.set(xlabel="Kariyer başarı skoru (puan)", ylabel="Eğitim öğrencisi sayısı", xlim=(0, 100))
    note(fig, .57, .70, "Hedefi bilinen öğrenciler",
         f"{tr(len(train))} eğitim kaydında medyan skor {tr(scores.median(), 2)} puan. "
         f"Sağ uçtaki son aralıkta tam 100 puan alan {tr(scores.eq(100).sum())} öğrenci bulunuyor.", 43)
    note(fig, .57, .40, "Tahmin edilecek öğrenciler",
         f"{tr(len(test))} test kaydında akademik, teknik ve sosyal özelliklere bir mentor yorumu eşlik ediyor. "
         "Tahmin edilen büyüklük, yarışmanın tanımladığı 0–100 puanlık skor.", 43)
    finish(pdf, fig, "Dağılım beş puanlık aralıklarda gösterilmiştir. Veri dosyaları   train.csv · test_x.csv")


def statistics(pdf, train, stats):
    feature = stats["pearson_target"].abs().idxmax()
    pair = train[[feature, TARGET]].dropna()
    star = stats.loc["github_avg_stars"]
    fig = page("İstatistiksel analiz", "Proje kalitesi ile hedef skor birlikte artıyor")
    ax = chart(fig, [.10, .22, .40, .47])
    cloud = ax.hexbin(pair[feature], pair[TARGET], gridsize=29, mincnt=1, cmap="viridis")
    ax.set(xlabel="Proje kalitesi (puan)", ylabel="Kariyer başarı skoru (puan)")
    fig.colorbar(cloud, ax=ax, label="Öğrenci sayısı", pad=.02)
    result = stats.loc[feature]
    note(fig, .55, .70, "En güçlü doğrusal ilişki",
         f"Her altıgen bir puan bölgesidir. {tr(result.paired_with_target)} öğrencide Pearson korelasyonu "
         f"{tr(result.pearson_target, 3)} ve Spearman sıra korelasyonu {tr(result.spearman_target, 3)}. "
         "Aynı proje puanında farklı kariyer skorları görülüyor.", 45)
    note(fig, .55, .39, "GitHub yıldızlarının sağ kuyruğu",
         f"Çarpıklık {tr(star.skewness, 2)}. {tr(star['count'])} dolu kaydın {tr(star.outside_iqr_fences)} tanesi "
         "Tukey sınırlarının dışında. Nadir yüksek değerleri koruduk.", 45)
    finish(pdf, fig, "Tukey sınırları   Q1 − 1,5 × IQR ve Q3 + 1,5 × IQR. Hesaplar   training_statistics.csv")


def quality_slide(pdf, quality):
    quality = quality.loc[["training", "test"]]
    training, test = quality.loc["training"], quality.loc["test"]
    fig = page("Veri kalitesi", "Eksik staj süresini öğrencinin staj sayısıyla yorumladık")
    ax = chart(fig, [.10, .21, .38, .48])
    for offset, field, color, label in [(-.18, "missing_before", OCHRE, "Önce"),
                                        (.18, "missing_after", TEAL, "Sonra")]:
        bars = ax.bar(np.arange(2) + offset, quality[field], .34, color=color, label=label)
        ax.bar_label(bars, labels=[tr(v) for v in quality[field]], padding=3)
    ax.set(xticks=[0, 1], xticklabels=["Eğitim", "Test"], ylabel="Eksik hücre sayısı",
           ylim=(0, quality.missing_before.max()*1.3))
    ax.legend(frameon=False)
    note(fig, .54, .70, "Doldurma kararı",
         f"Eğitimde staj sayısı sıfır olan {tr(training.structural_zero)} kaydın boş süresine sıfır yazdık. "
         "Staj yapmış öğrencilerin eksik süresini eğitimdeki stajyerlerin medyanıyla doldurduk.", 44)
    note(fig, .54, .40, "İki alan birbiriyle çelişirse",
         f"Sıfır staja karşılık pozitif süre bildiren {tr(training.flagged_conflicts)} eğitim ve "
         f"{tr(test.flagged_conflicts)} test kaydında süreyi koruduk ve bir çelişki göstergesi ekledik.", 44)
    finish(pdf, fig, "Grafik tüm sütunlardaki eksik hücreleri sayar. Dönüşüm özeti   quality_comparison.csv")


def similarity(pdf, neighbors):
    sample_size = len(neighbors)
    technical_match = neighbors.euclidean_neighbor.eq(neighbors.manhattan_neighbor).sum()
    text_match = neighbors.euclidean_neighbor.eq(neighbors.mentor_neighbor).sum()
    fig = page("Benzerlik ve uzaklık", "Teknik yakınlık ile metin benzerliği farklı")
    for x, metric, title in [(.075, "euclidean", "Öklid"), (.335, "manhattan", "Manhattan")]:
        matrix = pd.read_csv(OUTPUT / f"02_similarity/{metric}.csv", index_col=0)
        ax = fig.add_axes([x, .27, .22, .36])
        heat = ax.imshow(matrix, cmap="viridis", interpolation="nearest")
        ax.set(title=title, xlabel="Öğrenci sırası", xticks=[0, 5, 11], xticklabels=[1, 6, 12],
               yticks=[0, 5, 11], yticklabels=[1, 6, 12])
        fig.colorbar(heat, ax=ax, shrink=.73, pad=.025)
    note(fig, .61, .69, "İki teknik uzaklık",
         f"Kodlama, SQL ve problem çözme puanlarını standartlaştırdık. İki ölçü {sample_size} "
         f"örnek öğrencinin {technical_match} tanesi için aynı en yakın komşuyu seçti.", 35)
    note(fig, .61, .39, "Metindeki yakınlık",
         f"TF–IDF kosinüs benzerliği ve Öklid uzaklığı {text_match} öğrencide aynı komşuyu seçti. "
         "Bu karşılaştırma örneklem içindeki sıralamayı gösteriyor.", 35)
    finish(pdf, fig, "İki matriste öğrenci sırası aynıdır. Koyu hücre yakın profil, köşegen öğrencinin kendisidir.")


def protocol(pdf, folds, train):
    # Aynı öğrenci bölümleri iki deney için yeniden kullanılır.
    count = folds.fold.nunique()
    validation_n = len(train) // count
    fig = page("Deney düzeni", "İki deneyde de aynı Ridge modeli kullanıldı")
    note(fig, .065, .69, "Deney I  ·  Asgari düzenleme",
         "Ridge sayısal girdi istediği için eksik sayılara sıfır yazdık. Her kategoriye bir gösterge sütunu açtık. "
         "Mentor metnini TF–IDF ağırlıklarıyla temsil ettik.", 44)
    note(fig, .54, .69, "Deney II  ·  Ön işleme",
         "Staj kurallarını ve eksiklik göstergelerini ekledik. Eksik sayıları eğitim medyanlarıyla doldurduk, "
         "sayısal sütunları z-puanlarına dönüştürdük.", 44)
    note(fig, .065, .34, "Karşılaştırma koşulları",
         f"{count} katın her birinde {tr(len(train) - validation_n)} öğrenciyle eğitim, {tr(validation_n)} öğrenciyle "
         "doğrulama yaptık. Her iki deneyde ceza katsayısı α = 5. Kimlik ve hedef girdilerden çıkarıldı.", 94)
    finish(pdf, fig, "Katlar karıştırılarak oluşturuldu. Tohum 42. Öğrenilen dönüşümler yalnız ilgili eğitim katına uyduruldu.")


def performance(pdf, results, folds):
    labels = ["I - Asgari kodlama", "II - Ön işleme"]
    before, after = (results.loc[label] for label in labels)
    fig = page("Model performansı", "Ön işlemenin ortalama mutlak hataya etkisi sınırlı")
    ax = chart(fig, [.10, .25, .43, .42])
    for label, color, marker, name in zip(labels, [OCHRE, TEAL], ["o", "s"], ["Deney I", "Deney II"]):
        group = folds.loc[folds.experiment.eq(label)].sort_values("fold")
        ax.plot(group.fold, group.MAE, marker=marker, label=name, color=color)
    ax.set(xlabel="Doğrulama katı", ylabel="MAE (puan)", xticks=sorted(folds.fold.unique()))
    ax.legend(frameon=False)
    ax = fig.add_axes([.58, .28, .34, .39])
    ax.set_axis_off()
    metrics = [("MSE", "MSE (puan²)"), ("RMSE", "RMSE (puan)"), ("MAE", "MAE (puan)"), ("R2", "R²")]
    values = [[label, tr(before[key], 3), tr(after[key], 3)] for key, label in metrics]
    table = ax.table(cellText=values, colLabels=["Ölçüt", "Deney I", "Deney II"],
                     cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1.05, 1.8)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor("#dbeae5" if row == 0 else PAPER)
    delta = before.MAE - after.MAE
    fig.text(.065, .13, f"MAE ortalama {tr(delta, 3)} puan azaldı. Bu fark birlikte değişen işlemlerin toplam etkisidir.",
             fontsize=14, color=INK)
    finish(pdf, fig, "Her nokta ayrı bir doğrulama katını, tablo beş katın ortalamasını gösterir. fold_metrics.csv · mean_metrics.csv")


def text_experiment(pdf, weighted):
    fig = page("Ek deney", "Mentor metni tahmin hatasını azalttı")
    ax = chart(fig, [.16, .25, .35, .41])
    series = weighted.rename(index=MODELS).sort_values()
    bars = ax.barh(series.index, series, color=[TEAL] + ["#9aada8"]*(len(series)-1))
    ax.bar_label(bars, labels=[tr(value, 1) for value in series], padding=4)
    ax.set(xlabel="Yıl paylarıyla ağırlıklı MSE (puan²)", xlim=(0, series.max()*1.24))
    note(fig, .57, .70, "Neden yıl ağırlığı?",
         "Başvuru yıllarının payı eğitimde ve testte farklı. Her yılın kat dışı kare hatasını, "
         "o yılın testteki öğrenci payıyla ağırlıklandırdık.", 40)
    gain = weighted["Tabular"] - weighted["Combined"]
    note(fig, .57, .41, "Metin eklenince",
         f"Tabloya mentor metni eklenince ağırlıklı MSE {tr(gain, 2)} puan² azaldı. "
         "Model, en az üç eğitim belgesinde bulunan sözcükleri ve sözcük çiftlerini kullanıyor.", 40)
    finish(pdf, fig, "Test skorları bilinmiyor. Hatalar eğitim öğrencilerinin kat dışı tahminlerinden gelir. year_weighted_mse.csv")


def code_and_future_year(pdf, holdout):
    row = holdout.set_index("model").loc["Combined"]
    fig = page("Kod ve zaman kontrolü", "Son yıl öğrencileriyle zaman kontrolü")
    fig.text(.065, .69, "Doğrulama döngüsünden", fontsize=18, color=TEAL, weight="bold")
    snippet = ("model = estimator(x_fit, processed, kind)\n"
               "model.fit(x_fit, y_fit)\n"
               "predicted = model.predict(x_valid).clip(0, 100)\n"
               "predictions.iloc[valid] = predicted")
    fig.text(.065, .60, snippet, va="top", fontfamily="DejaVu Sans Mono", fontsize=15,
             linespacing=1.5, color=INK)
    note(fig, .065, .32, "Kodun etkisi",
         "Sözlük ve dönüşümler fit içinde öğrenilir. predict doğrulama öğrencilerini puanlar. "
         "Son satır tahmini öğrencinin kaynak tablodaki yerine yazar.", 57)
    note(fig, .65, .68, "Son başvuru yılı ayrılınca",
         f"Önceki yıllardaki {tr(row.egitim_ogrencisi)} öğrenciyle eğitilen birleşik modelin "
         f"{int(row.yil)} yılındaki {tr(row.ogrenci)} öğrencide MAE değeri {tr(row.MAE, 2)} puan. "
         "Bu düzen zaman sırasına uygun bir sınamadır.", 30)
    finish(pdf, fig, "study/experiments.py · study/sensitivity.py · temporal_holdout_metrics.csv")


def closing(pdf):
    fig = page("Sonuç ve kaynakça", "Bulguların kapsamı")
    note(fig, .065, .69, "Deneyin gösterdiği",
         "Aynı beş öğrenci bölümünde ön işleme küçük bir hata düşüşü sağladı. Yıl paylarına göre "
         "yapılan karşılaştırmada tablo ve metni birleştiren model en düşük hatayı verdi.", 48)
    note(fig, .065, .40, "Yorum sınırı",
         "Yarışma skoru gözlemsel bir hedef. İstihdam sonuçları ölçülmedi. Test etiketleri "
         "olmadığı için nihai test hatası bilinmiyor.", 48)
    fig.text(.60, .69, "Veri ve yöntem kaynakları", va="top", fontsize=18, color=TEAL, weight="bold")
    for i, (label, url) in enumerate(SOURCES.items()):
        fig.text(.60, .59-.08*i, label, color=TEAL, fontsize=13.5, url=url)
    finish(pdf, fig, "Ders ölçütleri   Veri Madenciliği Proje Ödevi Duyurusu · 2026–2027 Güz")


def contributions(pdf):
    fig = page("Proje ekibi", "Ekip üyelerinin katkıları")
    fig.text(.065, .64, "  ·  ".join(AUTHORS), fontsize=23, color=INK)
    fig.text(.065, .48, "Bireysel katkıların öğrenci bazında paylaşımı ekip onayı bekliyor.",
             fontsize=17, color=INK)
    finish(pdf, fig, "Veri Madenciliği  /  2026–2027 Güz")


def main():
    # Önce run_study.py ve run_sensitivity.py çalıştırılarak tablolar üretilir.
    _, train, test, _ = load_data()
    stats = pd.read_csv(OUTPUT / "01_data_understanding/training_statistics.csv", index_col=0)
    neighbors = pd.read_csv(OUTPUT / "02_similarity/neighbor_comparison.csv")
    quality = pd.read_csv(OUTPUT / "03_preprocessing/quality_comparison.csv", index_col="split")
    performance_dir = OUTPUT / "04_experimental_comparison"
    results = pd.read_csv(performance_dir / "mean_metrics.csv", index_col="experiment")
    folds = pd.read_csv(performance_dir / "fold_metrics.csv")
    extra = OUTPUT / "05_additional_experiments"
    weighted = pd.read_csv(extra / "year_weighted_mse.csv", index_col=0).iloc[:, 0]
    holdout = pd.read_csv(extra / "temporal_holdout_metrics.csv")
    destination = ROOT / "sunum/kariyer-analizi.pdf"
    with PdfPages(destination, metadata={"Title": "Öğrenci profillerinden kariyer başarı skoruna",
                                         "Author": " ve ".join(AUTHORS)}) as pdf:
        cover(pdf)
        dataset(pdf, train, test)
        statistics(pdf, train, stats)
        quality_slide(pdf, quality)
        similarity(pdf, neighbors)
        protocol(pdf, folds, train)
        performance(pdf, results, folds)
        text_experiment(pdf, weighted)
        code_and_future_year(pdf, holdout)
        closing(pdf)
        contributions(pdf)
    print(destination)


if __name__ == "__main__":
    main()
