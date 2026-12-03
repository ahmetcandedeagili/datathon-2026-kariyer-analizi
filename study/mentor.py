"""Türkçe mentor yorumları için açıklanabilir sayımlar ve kat içinde öğrenilen TF–IDF."""
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import r_regression
from sklearn.utils.validation import check_is_fitted
from sklearn.feature_extraction.text import TfidfVectorizer


# İfade listeleri başlangıçtaki dil gözlemlerini içerir ve bütün katlarda sabittir.
# Hiçbir öğrencinin puanı sayım sırasında okunmaz. Tam sözcük ve ifade eşleşmesi
# sayesinde örneğin "başarılı" sözcüğü "başarılıysa" biçiminde eşleşmez.
POSITIVE = (
    "güçlü", "başarılı", "yüksek", "sağlam", "etkileyici", "mükemmel",
    "dikkat çekici", "dikkat çekiyor", "dikkat çeken", "dikkate değer",
    "öne çıkıyor", "öne çıkan", "takdire değer", "potansiyeli büyük",
)
# "Ancak" bir karşıtlık işaretidir. Eleştiri sayımına alınması veriyle sınanacak
# bir varsayımdır. "Gelişmekte" de tamamlanmamış gelişim için kullanılan ipucudur.
NEGATIVE = (
    "ancak", "düşük", "yetersiz", "eksik", "zayıf", "sınırlı", "gelişmekte",
    "çalışması gerekiyor", "geliştirmesi gerekiyor", "geliştirilmesi gereken",
    "geliştirilmesi gerektiği", "daha fazla çalışma", "daha fazla pratik",
    "daha fazla deneyim", "gelişime açık", "gelişim alanları",
)
# Potansiyel ayrı bir eksendir. Aynı yorumda hem övgü hem potansiyel bulunabilir.
POTENTIAL = (
    "potansiyel", "potansiyeli", "potansiyelin", "potansiyelini", "potansiyeline",
    "potansiyeliniz", "potansiyelinizin", "potansiyele", "potansiyelinin",
    "umut verici", "gelecek vaat eden", "gelecek vadediyor", "gelecek vadeden",
)
STOP_WORDS = sorted({
    "bir", "bu", "şu", "o", "ve", "ile", "için", "olarak", "olan", "de", "da",
    "çok", "oldukça", "gibi", "ise", "hem", "özellikle", "onun", "ki",
})
SENTIMENT_COLUMNS = ["positive_count", "negative_count", "potential_count",
                     "sentiment_score", "positive_ratio"]


def turkish_lower(text):
    """Birleşik Unicode harflerini ve Türkçe I/İ ayrımını koruyarak küçült."""
    if pd.isna(text):
        return ""
    normalized = unicodedata.normalize("NFC", text)
    return normalized.translate(str.maketrans({"I": "ı", "İ": "i"})).lower()


def _phrase_pattern(phrases, *, allow_negation=False):
    # Uzun ifadelerin önceliği vardır. Boşluk farklılıklarına izin verilir,
    # sözcük sınırları ve noktalama ise iki ayrı ifadeyi yanlışlıkla birleştirmez.
    alternatives = [r"\s+".join(re.escape(word) for word in phrase.split())
                    for phrase in sorted(phrases, key=len, reverse=True)]
    # Övgüden hemen sonraki "değil/değildi/değildir" eşleşmeyi eleştiriye çevirir.
    ending = r"(?:\s+(?P<negated>değil(?:di|dir)?))?" if allow_negation else ""
    return re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)" + ending + r"(?!\w)")


_POSITIVE = _phrase_pattern(POSITIVE, allow_negation=True)
_NEGATIVE = _phrase_pattern(NEGATIVE)
_POTENTIAL = _phrase_pattern(POTENTIAL)


def sentiment_features(series):
    """Her öğrencinin yorumundan hedefe bakmadan beş sayısal özellik çıkar."""
    rows = []
    for text in series.map(turkish_lower):
        positive = negative = 0
        for match in _POSITIVE.finditer(text):
            if match.group("negated"):
                negative += 1
            else:
                positive += 1
        negative += len(_NEGATIVE.findall(text))
        potential = len(_POTENTIAL.findall(text))
        polar = positive + negative
        rows.append((positive, negative, potential, positive - negative,
                     positive / polar if polar else 0.0))
    return pd.DataFrame(rows, index=series.index, columns=SENTIMENT_COLUMNS)


def mentor_word_vectorizer():
    """Türkçe tekli/ikili terimlere ağırlık veren hedefsiz TF–IDF dönüşümü."""
    return TfidfVectorizer(
        preprocessor=turkish_lower, lowercase=False, stop_words=STOP_WORDS,
        ngram_range=(1, 2), min_df=3,
    )


class MentorTermSelector(TransformerMixin, BaseEstimator):
    """Eğitim katındaki mutlak Pearson korelasyonuna göre TF–IDF terimlerini seç."""
    def __init__(self, max_terms=100):
        self.max_terms = max_terms

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y):
        # Eğitimde her aday terime TF–IDF ağırlığı verilir. Hedefle doğrusal
        # ilişkiyi yalnız bu satırlarda hesaplarız. Doğrulamada aynı sütunlar kalır.
        self.vectorizer_ = mentor_word_vectorizer()
        try:
            matrix = self.vectorizer_.fit_transform(X)
        except ValueError as error:
            # Küçük ders örneklerinde üç yorumda birden geçen bir terim olmayabilir.
            empty_vocabulary = ("empty vocabulary", "After pruning, no terms remain",
                                "max_df corresponds to < documents than min_df")
            if not any(reason in str(error) for reason in empty_vocabulary):
                raise
            self.indices_ = np.array([], dtype=int)
            self.terms_ = np.array([], dtype=object)
            self.idf_ = np.array([], dtype=float)
            return csr_matrix((len(X), 0))

        if y is None:
            raise ValueError("Terim seçimi için eğitim hedefleri gereklidir.")
        target = np.asarray(y, dtype=float)
        if target.size != matrix.shape[0] or not np.isfinite(target).all():
            raise ValueError("Her yorum için sonlu bir eğitim hedefi gereklidir.")
        # Tüm etiketler eşitse her terim eşit kabul edilir. Eşitlikte sözlükteki
        # alfabetik sıra belirleyicidir; transform sırası da sözlük sırasını korur.
        scores = np.zeros(matrix.shape[1])
        if np.ptp(target) > 0:
            scores = np.abs(r_regression(matrix, target, force_finite=True))
        order = np.argsort(-scores, kind="stable")
        self.indices_ = np.sort(order[:self.max_terms])
        self.terms_ = self.vectorizer_.get_feature_names_out()[self.indices_]
        self.idf_ = self.vectorizer_.idf_[self.indices_]
        return matrix[:, self.indices_]

    def transform(self, X):
        # Burada yeniden öğrenme veya ikinci bir satır normalizasyonu yapılmaz.
        check_is_fitted(self, "indices_")
        if not self.indices_.size:
            return csr_matrix((len(X), 0))
        return self.vectorizer_.transform(X)[:, self.indices_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "terms_")
        return self.terms_.copy()


def mentor_vectorizer():
    """Tahmin hattındaki 100 terimlik, hedef gözetimli TF–IDF seçicisini kur."""
    return MentorTermSelector()
