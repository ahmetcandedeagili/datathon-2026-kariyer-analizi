"""Mentor metninin ek katkısı, ileri tarihe tahmin ve öğrenci gruplarının hataları."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ID, TARGET, OUTPUT
from .experiments import estimator, fit_final, predictors, regression_scores, validate, validation_splits

# Deney başlamadan belirlenen dört yaklaşım. Son yılın sonuçlarına göre liste değiştirilmez.
MODELS = ("Mean", "Text", "Tabular", "Combined")


def compare_modalities(train):
    # Dört yaklaşım aynı öğrencilerde sınanır. Her sütun kaynaktaki satır sırasını korur.
    features = predictors(train, True)
    splits = validation_splits(features)
    tables, predictions = [], {}
    for kind in MODELS:
        metrics, predictions[kind] = validate(features, train[TARGET], True, kind, splits=splits)
        tables.append(metrics.assign(Model=kind))
    return pd.concat(tables, ignore_index=True), pd.DataFrame(predictions)


def temporal_analysis(train, test, predictions):
    year = train["application_year"]
    if year.isna().any() or test["application_year"].isna().any():
        raise ValueError("Yıl analizi için her öğrencinin başvuru yılı gerekli.")

    # 1. Rastgele kat sonuçlarını testin yıl bileşimine uyarlamak için hata × pay toplanır.
    # Burada yalnızca testteki yıl sıklıkları kullanılır. Gerçek test skorlarını bilmiyoruz.
    weights = test["application_year"].value_counts(normalize=True).sort_index()
    by_year = predictions.sub(train[TARGET], axis=0).pow(2).groupby(year).mean()
    if not weights.index.isin(by_year.index).all():
        raise ValueError("Testte eğitimde temsil edilmeyen bir yıl var.")
    weighted = by_year.loc[weights.index].mul(weights, axis=0).sum().rename("Yıl ağırlıklı MSE")
    best = weighted.idxmin()

    # 2. İleri tarihe tahmin ayrı bir deneydir. Dört yaklaşımın da tüm dönüşümleri
    # geçmiş yıllardan öğrenilir. Son yılın etiketleri yalnız puan hesaplamasında açılır.
    # Yukarıda tüm yılların kat sonuçlarıyla seçilen 'best' bu deneyi yönlendirmez.
    latest = year.max()
    history = train.loc[year < latest]
    future = train.loc[year == latest]
    if history.empty:
        raise ValueError("Zamansal doğrulama için eğitimde en az iki farklı yıl gerekli.")
    x_fit, x_valid = predictors(history, True), predictors(future.drop(columns=TARGET), True)
    rows = []
    for kind in MODELS:
        model = estimator(x_fit, True, kind).fit(x_fit, history[TARGET])
        forecast = model.predict(x_valid).clip(0, 100)
        rows.append({"yil": latest, "egitim_ogrencisi": len(history), "ogrenci": len(future),
                     "model": kind, **regression_scores(future[TARGET], forecast)})
    return weights, by_year, weighted, best, pd.DataFrame(rows)


def subgroup_analysis(train, predictions, best):
    # Sapma = tahmin − gerçek. Örneğin +3, öğrencinin skorunu 3 puan yüksek tahmin etmektir.
    actual = train[TARGET]
    residual = predictions[best] - actual
    errors = pd.DataFrame({"mutlak_hata": residual.abs(), "sapma": residual,
                           "metin_kazanci": (predictions["Tabular"] - actual).abs()
                                           - (predictions["Combined"] - actual).abs()})

    # Yüz tavanına tam ulaşanlar ayrı gösterilir. 100'den küçük son olası ondalık
    # değere kadar olan skorlar bir önceki aralıktadır. Etiketler sınırları açıklar.
    bands = pd.cut(actual, [0, 50, 75, 90, np.nextafter(100., 0.), 100],
                   labels=["[0, 50]", "(50, 75]", "(75, 90]", "(90, 100)", "100"],
                   include_lowest=True)
    groups = {"yıl": train["application_year"], "rol": train["target_role"],
              "staj_çelişkisi": predictors(train, True)["internship_conflict"], "skor_aralığı": bands}
    summaries = {}
    for name, grouping in groups.items():
        summaries[name] = errors.groupby(grouping, observed=True, dropna=False).agg(
            adet=("mutlak_hata", "size"), MAE=("mutlak_hata", "mean"),
            sapma=("sapma", "mean"), metin_kazanci=("metin_kazanci", "mean"))

    fig, ax = plt.subplots(figsize=(7.8, 3.8), layout="constrained")
    summaries["yıl"]["MAE"].plot.bar(ax=ax, rot=0, color="#26716a")
    ax.set(xlabel="Başvuru yılı", ylabel="Ortalama mutlak hata (puan)",
           title=f"Başvuru yılına göre kat dışı tahmin hatası · {best}")
    plt.show()
    worst = pd.concat([train[[ID, TARGET, "target_role"]], predictions, errors], axis=1).nlargest(5, "mutlak_hata")
    errors.index = train[ID]
    return errors, pd.concat(summaries, names=["gruplama", "değer"]), worst


def export_additional(train, test, sample, best, metrics, weighted):
    # Ek deneyin seçim ölçütü yıl ağırlıklı MSE'dir. Ana deney kendi RMSE seçimini saklar.
    _, submission = fit_final(train, test, sample, True, best)
    folder = OUTPUT / "05_additional_experiments"
    folder.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(folder / "ablation_metrics.csv", index=False)
    weighted.to_csv(folder / "year_weighted_mse.csv")
    submission.to_csv(folder / "submission.csv", index=False)
    return submission
