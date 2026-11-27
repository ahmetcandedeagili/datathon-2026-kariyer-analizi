"""Kariyer projesinin ortak veri okuma ve temizleme kuralları."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

ID = "student_id"
TARGET = "career_success_score"
TEXT = "mentor_feedback_text"
CATEGORIES = ["department", "university_tier", "target_role", "hobby",
              "preferred_social_media_platform"]


def load_data():
    cache = Path(os.getenv("KAGGLEHUB_CACHE", Path.home() / ".cache/kagglehub"))
    folders = [Path("data"), Path.cwd(), cache / "competitions/datathon-2026"]
    if os.getenv("DATA_DIR"):
        folders = [Path(os.environ["DATA_DIR"])]
    for folder in folders:
        if (folder / "train.csv").is_file():
            break
    else:
        if os.getenv("DATA_DIR"):
            raise FileNotFoundError(f"train.csv bulunamadı: {folders[0]}")
        from kagglehub import competition_download
        folder = Path(competition_download("datathon-2026"))
    test_name = "test_x.csv" if (folder / "test_x.csv").exists() else "test.csv"
    paths = [folder / name for name in ("train.csv", test_name, "sample_submission.csv")]
    frames = [pd.read_csv(p, dtype={ID: "string"}, keep_default_na=False, na_values=[""])
              for p in paths]
    return paths, *frames


def normalize(frame):
    clean = frame.copy()
    for col in clean.columns:
        if col in [ID, TEXT, *CATEGORIES]:
            clean[col] = clean[col].astype("string").str.strip().replace("", pd.NA)
        else:
            clean[col] = pd.to_numeric(clean[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan)
            if col != TARGET:
                clean[col] = clean[col].mask(clean[col] < 0)
    if clean[ID].isna().any() or not clean[ID].is_unique:
        raise ValueError("Boş veya yinelenen öğrenci kimliği bulundu.")
    if TARGET in clean and not clean[TARGET].between(0, 100).all():
        raise ValueError("Geçersiz eğitim etiketi bulundu.")
    return clean


def prepare(frame):
    out = normalize(frame)
    months = out["internship_duration_months"]
    count = out["internship_count"]
    out["internship_conflict"] = (count.eq(0) & months.gt(0)).astype(int)
    out["internship_duration_unreported"] = months.isna().astype(int)
    out.loc[count.eq(0) & months.isna(), "internship_duration_months"] = 0
    for col in CATEGORIES + [TEXT]:
        out[col] = out[col].fillna("(bilinmiyor)")
    return out


def numeric_imputer():
    return ProfileImputer(strategy="median", add_indicator=True, keep_empty_features=True)


class ProfileImputer(SimpleImputer):
    """Süresi bilinmeyen stajı, staj bildiren eğitim öğrencileriyle karşılaştır."""

    def fit(self, X, y=None):
        super().fit(X, y)
        months = "internship_duration_months"
        observed = X.loc[X["internship_count"].gt(0), months].dropna()
        if len(observed):
            self.statistics_[X.columns.get_loc(months)] = observed.median()
        return self
