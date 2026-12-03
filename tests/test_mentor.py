"""Mentor yorumlarında işaret, Türkçe harf ve eğitim sözlüğü testleri."""
import unittest

import numpy as np
import pandas as pd

from study.mentor import MentorTermSelector, mentor_vectorizer, sentiment_features


class MentorTests(unittest.TestCase):
    def test_phrase_counts_ratio_and_row_alignment(self):
        texts = pd.Series(["DİKKAT ÇEKİCİ, güçlü ancak çalışması gerekiyor.",
                           "Potansiyeli büyük.", "Güçlü değil.", None], index=[5, 3, 9, 2])
        result = sentiment_features(texts)
        self.assertEqual(result.index.tolist(), texts.index.tolist())
        self.assertEqual(result.values.tolist(), [[2, 2, 0, 0, 0.5], [1, 0, 1, 1, 1],
                                                   [0, 1, 0, -1, 0], [0, 0, 0, 0, 0]])

    def test_vocabulary_uses_training_only_and_keeps_contrast(self):
        vectorizer = mentor_vectorizer()
        vectorizer.fit(["IŞIK İLETİŞİM ancak bu güçlü değil"] * 3, [0, 1, 2])
        words = vectorizer.get_feature_names_out().tolist()
        for word in ["ışık", "iletişim", "ancak", "değil", "güçlü değil"]:
            self.assertIn(word, words)
        self.assertNotIn("bu", words)
        self.assertEqual(vectorizer.transform(["doğrulamasözcüğü"]).nnz, 0)

    def test_selection_uses_fit_targets_and_keeps_fitted_terms(self):
        # Her terim üç eğitim belgesinde geçer. Hedef örüntüsünü değiştirince
        # tek bir yer için seçilen terim de değişmelidir.
        docs = ["elma", "armut", "kiraz"] * 3
        selector = MentorTermSelector(max_terms=1)
        training = selector.fit_transform(docs, [1, 0, 0] * 3)
        self.assertEqual(selector.get_feature_names_out().tolist(), ["elma"])
        np.testing.assert_allclose(training.toarray(), selector.transform(docs).toarray())
        self.assertEqual(selector.transform(["armut", "yeniterim"]).nnz, 0)
        selector.fit(docs, [0, 1, 0] * 3)
        self.assertEqual(selector.get_feature_names_out().tolist(), ["armut"])
        self.assertEqual(selector.idf_.size, 1)

    def test_empty_training_vocabulary(self):
        selector = mentor_vectorizer()
        self.assertEqual(selector.fit_transform(["", "", ""], [0, 1, 2]).shape, (3, 0))
        self.assertEqual(selector.transform(["yeni terim"]).shape, (1, 0))
