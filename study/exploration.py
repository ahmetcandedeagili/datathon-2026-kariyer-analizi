"""Eğitim verisini tanıma, teknik profil ve mentor metni benzerliğini inceleme."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from .data import ID, TARGET, TEXT, OUTPUT


# İki kümenin farklı satır sayılarıyla da karşılaştırılabilmesi için yüzdeler kullanılır.
def summarize(train, test):
    splits = {"Eğitim": train, "Test": test}
    numeric = train.select_dtypes(include="number")
    stats = numeric.describe().T
    stats["variance"] = numeric.var()
    stats["skewness"] = numeric.skew()
    stats["iqr"] = stats["75%"] - stats["25%"]
    # Tukey sınırlarını aşan gözlemler incelenebilir; bu sayım tek başına silme nedeni değildir.
    low = stats["25%"] - 1.5 * stats["iqr"]
    high = stats["75%"] + 1.5 * stats["iqr"]
    stats["outside_iqr_fences"] = (numeric.lt(low) | numeric.gt(high)).sum()
    # Her özellik için ortak dolu satırları kullanırız. Hedefin kendisi aday özellik değildir.
    predictors = numeric.drop(columns=TARGET)
    target = train[TARGET]
    stats["paired_with_target"] = predictors.notna().loc[target.notna()].sum()
    stats["pearson_target"] = predictors.corrwith(target, method="pearson")
    stats["spearman_target"] = predictors.corrwith(target, method="spearman")
    missing = pd.DataFrame({name: frame.isna().mean() * 100 for name, frame in splits.items()})
    roles = pd.DataFrame({name: frame.target_role.value_counts(normalize=True) * 100
                          for name, frame in splits.items()}).fillna(0)
    lengths = pd.DataFrame({name: frame[TEXT].str.split().str.len()
                            for name, frame in splits.items()})
    # Sayısal özeti teslim için saklarız. Grafikler Spyder oturumunda açılır.
    folder = OUTPUT / "01_data_understanding"
    folder.mkdir(parents=True, exist_ok=True)
    stats.to_csv(folder / "training_statistics.csv")
    charts = [(train[TARGET], "hist", "Kariyer başarı skoru", "Puan", "Öğrenci sayısı"),
              (missing.loc[missing.max(axis=1) > 0], "barh", "Eksik gözlemler", "Öğrenci (%)", ""),
              (roles, "barh", "Hedef kariyer rolleri", "Öğrenci (%)", ""),
              (lengths, "hist", "Mentor değerlendirmelerinin uzunluğu", "Sözcük sayısı", "Öğrenci sayısı")]
    for values, kind, title, xlabel, ylabel in charts:
        if values.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        values.plot(kind=kind, ax=ax, alpha=0.7)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        plt.show()

    # On bin nokta üst üste binebilir. Altıgenin rengi o bölgedeki öğrenci sayısını verir.
    usable = stats["pearson_target"].dropna()
    if not usable.empty:
        feature = usable.abs().idxmax()
        observed = train[[feature, TARGET]].dropna()
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        density = ax.hexbin(observed[feature], observed[TARGET], gridsize=36,
                            mincnt=1, cmap="viridis")
        fig.colorbar(density, ax=ax, label="Hücredeki öğrenci sayısı")
        ax.set(xlabel=feature, ylabel="Kariyer başarı skoru (puan)",
               title=f"Eğitimde hedefle en güçlü doğrusal ilişki  |  r = {usable[feature]:.3f}")
        plt.show()
    return stats, missing, roles, lengths


# Aynı öğrenciler ve aynı ölçek üzerinde iki uzaklık tanımını karşılaştırırız.
def compare_profiles(train):
    columns = ["coding_score", "sql_score", "problem_solving_score"]
    complete = train.set_index(ID)[columns].dropna()
    subset = complete.sample(min(12, len(complete)), random_state=42)
    scaler = StandardScaler().fit(complete)
    scaled = pd.DataFrame(scaler.transform(subset), index=subset.index, columns=columns)
    # Satır ve sütundaki kimlikler aynı öğrencileri aynı sırada gösterir.
    folder = OUTPUT / "02_similarity"
    folder.mkdir(parents=True, exist_ok=True)
    matrices = {}
    for metric in ("euclidean", "manhattan"):
        matrices[metric] = pd.DataFrame(pairwise_distances(scaled, metric=metric),
                                        index=subset.index, columns=subset.index)
        matrices[metric].to_csv(folder / f"{metric}.csv")
    return subset, scaled, matrices["euclidean"], matrices["manhattan"]


def profile_evidence(train, scaled, euclidean, manhattan):
    """Aynı örnek öğrencilerin teknik komşularını ve metin komşularını karşılaştır."""
    # Sözcüklerin ve ikili sözcük gruplarının ağırlığı, eğitimdeki tüm metinlerden öğrenilir.
    # Bu sözlük yalnızca betimsel analiz içindir. Model kendi sözlüğünü her eğitim katında kurar.
    texts = train.set_index(ID)[TEXT].fillna("")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    vectorizer.fit(texts)
    vectors = vectorizer.transform(texts.loc[scaled.index])
    cosine = pd.DataFrame(cosine_similarity(vectors), index=scaled.index, columns=scaled.index)
    # Sözcüğü olmayan bir metnin yönü tanımsızdır. Benzerlik aramasına katmayız.
    empty = vectors.getnnz(axis=1) == 0
    cosine.loc[empty, :] = np.nan
    cosine.loc[:, empty] = np.nan

    # Öğrencinin kendisiyle uzaklığı sıfırdır. Köşegeni maskeleyerek diğer öğrencilere bakarız.
    diagonal = np.eye(len(scaled), dtype=bool)
    euclidean_others = euclidean.mask(diagonal)
    manhattan_others = manhattan.mask(diagonal)
    cosine_others = cosine.mask(diagonal)
    neighbors = []
    for student in scaled.index:
        distances = euclidean_others.loc[student].dropna()
        if distances.empty:
            continue
        closest = distances.idxmin()
        farthest = distances.idxmax()
        similarities = cosine_others.loc[student].dropna()
        nearest_text = similarities.idxmax() if not similarities.empty else pd.NA
        neighbors.append({
            ID: student, "euclidean_neighbor": closest, "euclidean_min": distances[closest],
            "euclidean_farthest": farthest, "euclidean_max": distances[farthest],
            "manhattan_neighbor": manhattan_others.loc[student].idxmin(),
            "manhattan_min": manhattan_others.loc[student].min(),
            "mentor_neighbor": nearest_text, "mentor_cosine_max": similarities.max(),
            "mentor_cosine_for_euclidean_neighbor": cosine.loc[student, closest],
        })
    comparison = pd.DataFrame(neighbors)
    folder = OUTPUT / "02_similarity"
    folder.mkdir(parents=True, exist_ok=True)
    cosine.to_csv(folder / "mentor_cosine.csv")
    comparison.to_csv(folder / "neighbor_comparison.csv", index=False)

    if not comparison.empty:
        # Paralel koordinatlarda aynı öğrencinin üç z-puanı tek bir çizgiyle birleştirilir.
        example = comparison.iloc[0]
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for column, description, style in [(ID, "Referans", "-"),
                                           ("euclidean_neighbor", "En yakın", "--"),
                                           ("euclidean_farthest", "En uzak", ":")]:
            student = example[column]
            ax.plot(scaled.columns, scaled.loc[student], linestyle=style, marker="o",
                    label=f"{description} · {student}")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(title=f"Örneklemde Öklid uzaklığına göre teknik profiller (n = {len(scaled)})",
               ylabel="Eğitim ortalamasından uzaklık (standart sapma)")
        ax.legend()
        plt.show()
    return cosine, comparison
