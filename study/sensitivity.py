"""Aynı beş doğrulama katında mentor metninin katkısı ve öğrenci gruplarının hataları."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ID, TARGET
from .experiments import predictors, validate, validation_splits

# Karşılaştırma her girdi grubunda aynı öğrencileri kullanır.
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
    groups = {"rol": train["target_role"],
              "staj_çelişkisi": predictors(train, True)["internship_conflict"], "skor_aralığı": bands}
    summaries = {}
    for name, grouping in groups.items():
        summaries[name] = errors.groupby(grouping, observed=True, dropna=False).agg(
            adet=("mutlak_hata", "size"), MAE=("mutlak_hata", "mean"),
            sapma=("sapma", "mean"), metin_kazanci=("metin_kazanci", "mean"))

    fig, ax = plt.subplots(figsize=(7.8, 3.8), layout="constrained")
    summaries["rol"]["MAE"].sort_values().plot.barh(ax=ax, color="#26716a")
    ax.set(xlabel="Ortalama mutlak hata (puan)", ylabel="Hedef rol",
           title=f"Hedef role göre kat dışı tahmin hatası · {best}")
    plt.show()
    worst = pd.concat([train[[ID, TARGET, "target_role"]], predictions, errors], axis=1).nlargest(5, "mutlak_hata")
    errors.index = train[ID]
    return errors, pd.concat(summaries, names=["gruplama", "değer"]), worst
