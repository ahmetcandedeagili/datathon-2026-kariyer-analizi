"""Kaynak CSV gerektirmeyen küçük regresyon testleri. Çalıştırma: python -m unittest discover -s tests"""
import unittest

import numpy as np
import pandas as pd

from study.data import CATEGORIES, ID, NUMERIC_FIELDS, TARGET, TEXT, validate_splits
from study.experiments import predictors, validate, validation_splits
from study.preprocessing import numeric_imputer, prepare
from study.presentation import present


def profiles(size=15):
    """Gerçek öğrencilere ait olmayan küçük bir veri şeması kur."""
    frame = pd.DataFrame({c: np.ones(size) for c in NUMERIC_FIELDS})
    for c in CATEGORIES:
        frame[c] = "grup"
    frame[TEXT] = "deneme kaydı"
    frame[ID] = [f"test-{i}" for i in range(size)]
    frame[TARGET] = np.arange(size, dtype=float)
    return frame


class StudyTests(unittest.TestCase):
    def test_schema_and_ids(self):
        train = profiles()
        test = train.drop(columns=TARGET).assign(student_id=lambda f: "dis-" + f[ID])
        sample = test.iloc[:2][[ID]].assign(career_success_score=0)
        validate_splits(train, test, sample)
        # İki dosyadan da aynı sütunu silmek uyumlu görünen fakat eksik bir şema üretir.
        with self.assertRaises(ValueError):
            validate_splits(train.drop(columns="cgpa"), test.drop(columns="cgpa"), sample)
        test.loc[0, ID] = "  " + train.loc[0, ID]
        with self.assertRaises(ValueError):
            validate_splits(train, test, sample)

    def test_training_only_imputation_and_conflict_flags(self):
        raw = profiles(5)
        raw["internship_count"] = [0, 1, 1, 2, 0]
        raw["internship_duration_months"] = [np.nan, 2, np.nan, 6, 3]
        clean = prepare(raw)
        self.assertEqual(clean["internship_conflict"].tolist(), [0, 0, 0, 0, 1])
        self.assertEqual(clean["internship_duration_unreported"].tolist(), [1, 0, 1, 0, 0])
        self.assertTrue(pd.isna(raw.loc[0, "internship_duration_months"]))
        self.assertEqual(clean.loc[0, "internship_duration_months"], 0)
        fields = ["internship_count", "internship_duration_months"]
        imputer = numeric_imputer().fit(clean[fields])
        # Testin tek gözlenen süresi 100 ay olsa da boşluğa eğitim medyanı olan 4 yazılmalı.
        future = pd.DataFrame([[1, 100], [1, np.nan]], columns=fields)
        self.assertEqual(imputer.transform(future)[1, 1], 4)

    def test_folds_and_out_of_fold_alignment(self):
        frame = profiles().set_axis(range(20, 35))
        x = predictors(frame, False)
        self.assertFalse({ID, TARGET}.intersection(x.columns))
        folds = validation_splits(frame)
        metrics, predicted = validate(x, frame[TARGET], False, kind="Mean", splits=folds)
        self.assertEqual(len(metrics), 5)
        self.assertTrue(predicted.index.equals(frame.index))
        self.assertEqual(sorted(np.concatenate([v for _, v in folds])), list(range(len(frame))))
        for fit, valid in folds:
            self.assertFalse(set(fit).intersection(valid))
            np.testing.assert_allclose(predicted.iloc[valid], frame[TARGET].iloc[fit].mean())

    def test_spyder_cell_rerun_updates_dictionary(self):
        old = present({"sonuc": 1}, {"sonuc": "İlk çalıştırma"})
        new = present({"sonuc": 2}, {"sonuc": "Yeniden çalıştırma"}, previous=old)
        self.assertEqual(new["açıklama"].tolist(), ["Yeniden çalıştırma"])


if __name__ == "__main__":
    unittest.main()
