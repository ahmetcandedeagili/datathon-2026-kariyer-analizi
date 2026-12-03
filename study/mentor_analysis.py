"""Mentor yorumlarının hedefle ilişkisi ve özellik gruplarının beş katlı karşılaştırması."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import ID, OUTPUT, TARGET, TEXT
from .experiments import METRICS, estimator, predictors, regression_scores, validation_splits
from .mentor import SENTIMENT_COLUMNS, mentor_vectorizer, mentor_word_vectorizer


def correlation_tables(features, target):
    """Etiketli eğitim kümesini betimler. Bu tablolar doğrulama modellerine verilmez."""
    # Her sayısal alan, dolu olduğu öğrencilerde hedefle eşleştirilir. n sütunu
    # eksik gözlemler yüzünden hangi korelasyonun kaç öğrenciye dayandığını gösterir.
    numeric = features.select_dtypes("number")
    signals = pd.DataFrame({"n": numeric.count(), "pearson_r": numeric.corrwith(target)})
    signals["mutlak_r_sirasi"] = signals.pearson_r.abs().rank(method="min", ascending=False)
    signals = signals.sort_values("mutlak_r_sirasi").rename_axis("ozellik").reset_index()

    # Betimsel sözlük etiketli kümedeki |Pearson r| ile seçildiğinden buradaki
    # ilişkiler seçimden etkilenir. Kat hataları için seçim eğitimde tekrarlanır.
    vectorizer = mentor_vectorizer()
    matrix = vectorizer.fit_transform(features[TEXT], target)
    weights = pd.DataFrame(matrix.toarray(), columns=vectorizer.get_feature_names_out(),
                           index=features.index)
    appears = weights.gt(0)
    terms = pd.DataFrame({"belge_sayisi": appears.sum(), "tfidf_pearson_r": weights.corrwith(target),
                          "varlik_pearson_r": appears.astype(float).corrwith(target)})
    # Terimler negatiften pozitife sıralanır. “ancak”ın varlığını ve ağırlığını
    # ayrı ölçeriz: terim geçen tüm belgeler aynı TF–IDF ağırlığını almayabilir.
    terms = terms.sort_values("tfidf_pearson_r")
    terms["negatiften_sira"] = terms.tfidf_pearson_r.rank(method="min")
    terms["secili_terim"] = True
    if "ancak" not in terms.index:
        # İncelenen sözcük 100 terim arasına girmese de bilinen hipotezi ölç.
        full = mentor_word_vectorizer()
        all_words = full.fit_transform(features[TEXT])
        if "ancak" in full.vocabulary_:
            weight = pd.Series(all_words[:, full.vocabulary_["ancak"]].toarray().ravel(),
                               index=features.index)
            occurs = weight.gt(0)
            terms.loc["ancak"] = {"belge_sayisi": occurs.sum(), "tfidf_pearson_r": weight.corr(target),
                                  "varlik_pearson_r": occurs.astype(float).corr(target),
                                  "secili_terim": False}
    return signals, terms.rename_axis("terim").reset_index()


def compare_mentor_features(features, target):
    """Sabit öğrenci katlarında birer özellik grubunun katkısını ölçer."""
    sentiment = list(SENTIMENT_COLUMNS)
    roles = [field for field in features if field.startswith("role_gap_")]
    # İlk satır, projenin önceki sınırsız sözcük sözlüğünü referans alır.
    # Sonraki dört satırda 100 terimli aynı yöntem ve aynı Ridge ayarları vardır.
    options = [
        ("Önceki TF–IDF", sentiment + roles, True),
        ("100 terim", sentiment + roles, False),
        ("100 terim + duygu", roles, False),
        ("100 terim + rol", sentiment, False),
        ("100 terim + duygu + rol", [], False),
        ("Önceki TF–IDF + duygu + rol", [], True),
    ]
    splits = validation_splits(features)
    rows = []
    for label, excluded, legacy in options:
        inputs = features.drop(columns=excluded)
        for fold, (fit, valid) in enumerate(splits, 1):
            model = estimator(inputs, True)
            if legacy:
                # Tarihsel modeli yeniden üretmek için yalnız metin dönüştürücüsünü
                # o sürümün ayarlarına getir. Sayısal ve kategorik adımlar ortaktır.
                model.set_params(columntransformer__feedback=TfidfVectorizer(
                    min_df=3, ngram_range=(1, 2)))
            model.fit(inputs.iloc[fit], target.iloc[fit])
            predictions = model.predict(inputs.iloc[valid]).clip(0, 100)
            rows.append({"model": label, "fold": fold, "egitim_n": len(fit),
                         "dogrulama_n": len(valid), **regression_scores(target.iloc[valid], predictions)})

    # Aynı katlardaki farkları karşılaştırarak öğrenci dağılımını sabit tutarız.
    folds = pd.DataFrame(rows)
    reference = folds.loc[folds.model.eq(options[0][0])].set_index("fold").MSE
    folds["referanstan_mse_farki"] = folds.MSE - folds.fold.map(reference)
    summary = folds.groupby("model", sort=False)[METRICS + ["referanstan_mse_farki"]].mean()
    return folds, summary.reset_index()


def analyze_mentor(train):
    """Spyder ve notebook için öğrenci düzeyinde inceleme ve toplu kanıt tabloları."""
    features = predictors(train, True)
    target = train[TARGET]
    mentor_rows = pd.concat([train[[ID, TEXT]], features[list(SENTIMENT_COLUMNS)], target], axis=1)
    signals, terms = correlation_tables(features, target)
    folds, summary = compare_mentor_features(features, target)
    tables = {"numeric_correlations": signals, "term_correlations": terms,
              "ablation_folds": folds, "ablation_summary": summary}
    # Metinleri yeniden dosyaya kopyalamayız. Öğrenci satırları Variable Explorer'da
    # incelenebilir, yalnız toplu kanıt ve kat ölçümleri CSV olarak kaydedilir.
    folder = OUTPUT / "06_mentor_analysis"
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    return {"mentor_rows": mentor_rows, **tables}
