"""Aynı öğrencilerde, aynı Ridge ayarlarıyla ön işleme öncesi ve sonrası deney."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORIES, ID, OUTPUT, TARGET, TEXT
from .mentor import SENTIMENT_COLUMNS, mentor_vectorizer
from .preprocessing import numeric_imputer, prepare

METRICS = ["MSE", "RMSE", "MAE", "R2"]
TIMES = ["egitim_sn", "tahmin_sn"]


def predictors(frame, processed):
    """Model girdilerini hazırla. Kimlik ve bilinmesi istenen sonuç modele verilmez."""
    data = prepare(frame) if processed else frame.copy()
    data = data.drop(columns=[ID, TARGET], errors="ignore")
    data[TEXT] = data[TEXT].fillna("")
    if not processed:
        # Ridge bir sayı matrisi ister. Eksik/sayısala çevrilemeyen hücreleri aşağıdaki
        # temel model sabit 0 ile doldurur. Bu kolda öğrenilmiş medyan ve ölçekleme yok.
        numeric = data.columns.difference([*CATEGORIES, TEXT], sort=False)
        data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        data[CATEGORIES] = data[CATEGORIES].fillna("(unknown)")
    return data


def estimator(features, processed, kind="Combined"):
    """İstenen girdi gruplarını birleştiren yeni bir model kur."""
    if kind == "Mean":
        return DummyRegressor(strategy="mean")

    steps = []
    if kind in ("Combined", "Tabular"):
        numeric = features.select_dtypes("number").columns
        if kind == "Tabular":
            numeric = numeric.drop(SENTIMENT_COLUMNS, errors="ignore")
        if processed:
            # Medyanı, ortalamayı ve standart sapmayı yalnız model.fit'e verilen satırlar belirler.
            transform = make_pipeline(numeric_imputer(), StandardScaler())
        else:
            transform = SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True)
        # One-hot kodlama her kategoriye bir gösterge sütunu verir.
        steps.append(("numeric", transform, numeric))
        steps.append(("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES))

    if kind in ("Combined", "Text"):
        # İşlenmiş kolda metin terimlerini eğitim katındaki hedef ilişkisiyle seç.
        # Yalnız metin deneyine de mentor yorumundan türetilmiş duygu göstergeleri girer.
        if kind == "Text" and processed:
            steps.append(("sentiment", StandardScaler(), SENTIMENT_COLUMNS))
        vectorizer = mentor_vectorizer() if processed else TfidfVectorizer(min_df=3, ngram_range=(1, 2))
        steps.append(("feedback", vectorizer, TEXT))

    # alpha=5 katsayıların aşırı büyümesini cezalandırır. İki deneyde de değeri aynıdır.
    return make_pipeline(ColumnTransformer(steps), Ridge(alpha=5, solver="lsqr", tol=1e-5))


def regression_scores(actual, predicted):
    """MSE kare puan, RMSE ve MAE puan, R² ise birimsizdir."""
    mse = mean_squared_error(actual, predicted)
    return {"MSE": mse, "RMSE": np.sqrt(mse),
            "MAE": mean_absolute_error(actual, predicted), "R2": r2_score(actual, predicted)}


def validation_splits(frame):
    # Bir kez karıştırıp 5 gruba ayır. Her model aynı grup listesiyle çalışacak.
    return list(KFold(n_splits=5, shuffle=True, random_state=42).split(frame))


def validate(features, target, processed, kind="Combined", *, splits=None):
    """Her öğrenci için, o öğrenciyi eğitimde görmemiş bir modelden tahmin üret."""
    if splits is None:
        splits = validation_splits(features)
    predictions = pd.Series(index=features.index, dtype=float)
    rows = []
    for fold, (fit, valid) in enumerate(splits, 1):
        x_fit, x_valid = features.iloc[fit], features.iloc[valid]
        y_fit, actual = target.iloc[fit], target.iloc[valid]
        model = estimator(x_fit, processed, kind)

        # Süreler diskteki dosyaları okumayı içermez. Fit süresi kat içinde öğrenilen
        # dönüşümleri ve Ridge eğitimini; tahmin süresi dönüşümü ve predict'i kapsar.
        start = perf_counter()
        model.fit(x_fit, y_fit)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predicted = model.predict(x_valid).clip(0, 100)
        predict_seconds = perf_counter() - start

        predictions.iloc[valid] = predicted
        rows.append({"fold": fold, "egitim_n": len(fit), "dogrulama_n": len(valid),
                     **regression_scores(actual, predicted),
                     "egitim_sn": fit_seconds, "tahmin_sn": predict_seconds})
    return pd.DataFrame(rows), predictions


def fit_final(train, test, sample, processed, kind="Combined"):
    # Son model tüm etiketli kayıtları kullanır. Test kimlikleri kaynak sırasını korur.
    features = predictors(train, processed)
    model = estimator(features, processed, kind).fit(features, train[TARGET])
    predicted = model.predict(predictors(test, processed)[features.columns]).clip(0, 100)
    submission = pd.DataFrame({ID: test[ID], TARGET: predicted})[sample.columns]
    return model, submission


def original_column_importance(train, processed, split):
    """Ham sütunun öğrenciyle bağını koparınca doğrulama MAE'sindeki değişimi ölç."""
    fit, valid = split
    training, validation = train.iloc[fit], train.iloc[valid]
    x_fit = predictors(training, processed)
    model = estimator(x_fit, processed).fit(x_fit, training[TARGET])

    def error(raw):
        x = predictors(raw, processed)
        return mean_absolute_error(validation[TARGET], model.predict(x).clip(0, 100))

    baseline = error(validation)
    rng = np.random.default_rng(42)
    # Her sütun için aynı üç karıştırmayı kullanarak karşılaştırmayı tekrarlanabilir tut.
    orders = [rng.permutation(len(validation)) for _ in range(3)]
    rows = []
    for column in train.columns:
        role = {ID: "Kimlik", TARGET: "Hedef"}.get(column, "Model girdisi")
        change = np.nan
        if role == "Model girdisi":
            shuffled = validation.copy()
            differences = []
            for order in orders:
                # Ham alanı karıştırınca ona bağlı göstergeler ve metin vektörü yeniden oluşur.
                shuffled[column] = validation[column].iloc[order].to_numpy()
                differences.append(error(shuffled) - baseline)
            change = np.mean(differences)
        rows.append({"sutun": column, "rol": role, "agirlik_mae_puani": change})
    return pd.DataFrame(rows).sort_values("agirlik_mae_puani", ascending=False, ignore_index=True)


def evaluate(train, test, sample, *, include_weights=False):
    folder = OUTPUT / "04_experimental_comparison"
    folder.mkdir(parents=True, exist_ok=True)
    # Aynı katın aynı doğrulama öğrencilerini içermesini listenin paylaşılması sağlar.
    splits = validation_splits(train)
    options = {"I - Asgari kodlama": False, "II - Ön işleme": True}
    tables = []
    for label, processed in options.items():
        metrics, _ = validate(predictors(train, processed), train[TARGET], processed, splits=splits)
        tables.append(metrics.assign(experiment=label))
    folds = pd.concat(tables, ignore_index=True)
    summary = folds.groupby("experiment", sort=False)[METRICS + TIMES].mean()
    folds.to_csv(folder / "fold_metrics.csv", index=False)
    summary.to_csv(folder / "mean_metrics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for metric, unit, ax in zip(["MSE", "MAE"], ["puan²", "puan"], axes):
        summary[metric].plot.bar(ax=ax, rot=0, color=["#387879", "#c07a36"])
        ax.set(xlabel="", ylabel=f"{metric} ({unit})")
        ax.bar_label(ax.containers[0], fmt="%.2f", padding=2)
        ax.margins(y=0.14)
    fig.suptitle("Aynı beş doğrulama katında ortalama hata")
    plt.show()

    # Model seçimi için birincil ölçüt önceden belirlenir. Düşük ortalama MSE daha iyidir.
    choice = summary["MSE"].idxmin()
    print("\nAynı katlardaki ortalama ölçütler ve süreler\n", summary.round(4).to_string())
    differences = summary.iloc[1] - summary.iloc[0]
    print(f"Ön işleme sonrası eksi öncesi: MSE {differences.MSE:+.3f} puan², "
          f"MAE {differences.MAE:+.3f} puan. Test için seçilen kol: {choice}.")
    print("Süreler bu çalıştırmada kat başına ölçülen saniyedir; bilgisayara ve yüke bağlıdır.")

    processed = options[choice]
    model, submission = fit_final(train, test, sample, processed)
    submission.to_csv(folder / "submission.csv", index=False)
    # İlk mentor metninin sıfırdan büyük terim ağırlıklarını, son modelin sözlüğüyle göster.
    vectorizer = model.named_steps["columntransformer"].named_transformers_["feedback"]
    document = predictors(train.iloc[:1], processed)[TEXT]
    vector = vectorizer.transform(document).tocoo()
    terms = pd.DataFrame({"terim": vectorizer.get_feature_names_out()[vector.col],
                          "idf": vectorizer.idf_[vector.col], "tf_idf": vector.data})
    terms = terms.sort_values("tf_idf", ascending=False).reset_index(drop=True)
    if include_weights:
        weights = original_column_importance(train, processed, splits[0])
        return folds, summary, submission, terms, weights
    return folds, summary, submission, terms
