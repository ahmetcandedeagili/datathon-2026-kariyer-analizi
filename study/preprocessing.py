"""Alan kuralları, eğitimden öğrenilen doldurma ve kalite karşılaştırması."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .data import CATEGORIES, ID, OUTPUT, TARGET, TEXT
from .mentor import SENTIMENT_COLUMNS, sentiment_features


# Bu işlev biçim ve değer temizliği yapar. Z-puanına dönüştürme model hattındadır.
def normalize(frame):
    clean = frame.copy()
    for col in clean:
        if col in [ID, TEXT, *CATEGORIES]:
            clean[col] = clean[col].astype("string").str.strip().replace("", pd.NA)
        else:
            values = pd.to_numeric(clean[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            # Bu şemadaki sayılar puan, yıl, adet, süre veya orandır. Hepsi sıfır ya da pozitiftir.
            clean[col] = values if col == TARGET else values.mask(values < 0)
            if col == "attendance_rate":
                clean[col] = clean[col].where(clean[col].le(100))
    # Kimlikler ve etiketler tahminle doldurulmaz.
    if clean[ID].isna().any() or not clean[ID].is_unique:
        raise ValueError("Eksik veya yinelenen öğrenci kimliği.")
    if TARGET in clean and (clean[TARGET].isna().any() or not clean[TARGET].between(0, 100).all()):
        raise ValueError("Geçersiz eğitim skoru.")
    return clean


# Staj yokken süre boşsa sıfır kabul ederiz; pozitif bir süreyi silmeden çelişkiyi işaretleriz.
def prepare(frame):
    return prepare_normalized(normalize(frame))


def prepare_normalized(normalized):
    """Doğrulanmış alanlara, diğer öğrencilerin bilgisini gerektirmeyen kuralları uygular."""
    out = normalized.copy()
    months, count = out["internship_duration_months"], out["internship_count"]
    out["internship_conflict"] = (count.eq(0) & months.gt(0)).astype(int)
    out["internship_duration_unreported"] = months.isna().astype(int)
    out.loc[count.eq(0) & months.isna(), "internship_duration_months"] = 0
    # Repo yoksa yalnız eksik yıldız ortalamasını sıfır yap. Kayıtlı değer korunur.
    repos = out["github_repo_count"]
    stars = "github_avg_stars"
    out.loc[repos.eq(0) & out[stars].isna(), stars] = 0
    # Ortalama ile toplam farklı birimlerdir. Eksik toplamı transform aşamasında tamamlarız.
    out["github_total_stars_estimate"] = repos * out[stars]
    # Sabit belirteç, eksik kategori veya metinle de işlem yapılabilmesini sağlar.
    for col in CATEGORIES + [TEXT]:
        out[col] = out[col].fillna("(unknown)")
    # Aynı genel kodlama düzeyinde, hedef role özgü sınavdaki farkı ayrı ölç.
    # Eşleştirme veri sözlüğüne dayanır. Karşılığı olmayan rollerde gösterge sıfırdır.
    for role, skill in ROLE_SKILLS.items():
        gap = out[skill] - out["coding_score"]
        out[role_column(role)] = gap.where(out["target_role"].eq(role), 0.0)
    return out.join(sentiment_features(out[TEXT]))


ROLE_SKILLS = {
    "Backend Developer": "backend_score",
    "Frontend Developer": "frontend_score",
    "Data Scientist": "machine_learning_score",
    "AI Engineer": "machine_learning_score",
    "Cloud Engineer": "cloud_score",
    "DevOps Engineer": "devops_score",
    "Data Analyst": "sql_score",
    "Product Analyst": "sql_score",
}


def role_column(role):
    return "role_gap_" + role.lower().replace(" ", "_")


STARS = "github_avg_stars"
REPOS = "github_repo_count"
MONTHS = "internship_duration_months"
COUNT = "internship_count"
TOTAL = "github_total_stars_estimate"
OPEN = "open_source_contribution_count"
SCORE_INPUTS = {
    "hr_interview_score": ["communication_score", "teamwork_score", "presentation_score"],
    "linkedin_profile_score": ["cv_quality_score", "communication_score", "certification_count"],
}


def repo_group(count):
    # Sınırlar sabittir; test verisine bakarak belirlenmez.
    return pd.cut(count, [-1, 0, 3, 9, float("inf")], labels=["0", "1–3", "4–9", "10+"])


class ProfileImputer(SimpleImputer):
    """Önce temel sayısal matrisi oluşturur, alan kurallarını yalnız eksik hücrelere uygular."""
    def fit(self, X, y=None):
        super().fit(X, y)
        self.rates_ = {}
        for field, count in [(STARS, REPOS), (MONTHS, COUNT)]:
            if field not in X:
                continue
            known = X[field].notna() & X[count].gt(0)
            n = X.loc[known, count]
            if n.empty:
                raise ValueError(f"{field} için pozitif adetli eğitim örneği bulunamadı.")
            # Yıldız alanı ortalama, staj süresi ise toplam olarak kaydedilmiştir.
            values = X.loc[known, field]
            total = (values * n).sum() if field == STARS else values.sum()
            self.rates_[field] = total / n.sum()
        if OPEN in X:
            self.group_means_ = X[OPEN].groupby(repo_group(X[REPOS]), observed=True).mean()
            self.open_mean_ = X[OPEN].mean()
            if pd.isna(self.open_mean_):
                raise ValueError("Katkı sayısını öğrenmek için gözlenmiş eğitim değeri gerekli.")
        self.models_ = {}
        for field, cols in SCORE_INPUTS.items():
            if field in X:
                known = X[field].notna()
                if not known.any():
                    raise ValueError(f"{field} için bilinen eğitim puanı yok.")
                model = make_pipeline(SimpleImputer(strategy="mean", keep_empty_features=True),
                                      StandardScaler(), Ridge(alpha=1.0))
                self.models_[field] = model.fit(X.loc[known, cols], X.loc[known, field])
        return self

    def transform(self, X):
        # Ana doldurucu eksiklik göstergelerini özgün maske üzerinden üretir.
        result = super().transform(X)
        for field, rate in self.rates_.items():
            count = REPOS if field == STARS else COUNT
            missing = X[field].isna().to_numpy()
            counts = result[missing, X.columns.get_loc(count)]
            estimate = np.where(counts > 0, rate, 0) if field == STARS else counts * rate
            result[missing, X.columns.get_loc(field)] = estimate
        if TOTAL in X:
            result[:, X.columns.get_loc(TOTAL)] = result[:, X.columns.get_loc(REPOS)] * result[:, X.columns.get_loc(STARS)]
        if OPEN in X:
            missing = X[OPEN].isna()
            estimates = repo_group(X.loc[missing, REPOS]).map(self.group_means_).astype(float)
            result[missing, X.columns.get_loc(OPEN)] = np.rint(estimates.fillna(self.open_mean_))
        for field, model in self.models_.items():
            missing = X[field].isna()
            if missing.any():
                estimates = model.predict(X.loc[missing, SCORE_INPUTS[field]])
                result[missing, X.columns.get_loc(field)] = estimates.clip(0, 100)
        return result


def numeric_imputer():
    return ProfileImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def field_quality(raw, normalized, prepared, exported, fill_values):
    """Her kaynak sütunda, eksik hücre sayısını uygulanan işlemlerle uzlaştırır."""
    rows = []
    for field in raw:
        before = int(raw[field].isna().sum())
        invalid = int((raw[field].notna() & normalized[field].isna()).sum())
        rule_filled = int((normalized[field].isna() & prepared[field].notna()).sum())
        imputed = int((prepared[field].isna() & exported[field].notna()).sum())
        after = int(exported[field].isna().sum())
        if before + invalid != rule_filled + imputed + after:
            raise ValueError(f"{field}: eksik değer sayıları yapılan işlemlerle uyuşmuyor.")
        rows.append({
            "field": field, "missing_before": before, "missing_before_pct": 100 * before / len(raw),
            "invalid_to_missing": invalid,
            "structural_zero": rule_filled if field in (MONTHS, STARS) else 0,
            "text_placeholder": rule_filled if field in CATEGORIES + [TEXT] else 0,
            "numeric_imputed": imputed, "yontem": fill_values.loc[field, "yontem"] if field in fill_values.index else "",
            "egitim_parametresi": fill_values.loc[field, "egitim_parametresi"] if field in fill_values.index else None,
            "missing_after": after,
        })
    return pd.DataFrame(rows)


def audit_rules(raw, normalized, prepared):
    """Bir öğrenci birden fazla koşulu sağlayabilir; kural toplamları toplanmaz."""
    count, months = normalized["internship_count"], normalized["internship_duration_months"]
    stars_missing = normalized["github_avg_stars"].isna()
    contributions_missing = normalized["open_source_contribution_count"].isna()
    checks = [
        ("missing_any", raw.isna().any(axis=1), "En az bir kaynak hücresi boş.", "Alan bazında doldur."),
        ("duplicate_profile", raw.drop(columns=[ID, TARGET], errors="ignore").duplicated(),
         "Kimlik ve hedef hariç aynı profilin ilkinden sonraki kopyası.", "Kaynak kaydını incele."),
        ("zero_stints_missing_months", count.eq(0) & months.isna(),
         "Staj sayısı sıfır ve süre eksik.", "Süreyi sıfır yap, bildirilmedi göstergesini koru."),
        ("positive_stints_missing_months", count.gt(0) & months.isna(),
         "Staj sayısı pozitif ve süre eksik.", "Staj sayısını eğitimdeki staj başına ay ile çarp."),
        ("zero_stints_positive_months", prepared["internship_conflict"].eq(1),
         "Staj sayısı sıfır ve kayıtlı süre pozitif.", "Kaynak süreyi koru, çelişki göstergesi ekle."),
        ("positive_stints_zero_months", count.gt(0) & months.eq(0),
         "Staj sayısı pozitif ve kayıtlı süre sıfır.", "Bir aydan kısa staj mümkün; kaydı koru."),
        ("github_both_missing", stars_missing & contributions_missing,
         "Ortalama yıldız ve açık kaynak katkısı birlikte eksik.", "Yıldız için repo katsayısı, katkı için repo grubunun ortalaması."),
        ("github_one_missing", stars_missing ^ contributions_missing,
         "İki GitHub alanından yalnızca biri eksik.", "Ortak eksiklik örüntüsünü kontrol et."),
        ("zero_repos_positive_stars", normalized["github_repo_count"].eq(0) & normalized["github_avg_stars"].gt(0),
         "Repo sayısı sıfır ve ortalama yıldız pozitif.", "Kaynak doğrulaması gerektiren ölçümleri koru."),
    ]
    return pd.DataFrame([
        {"rule": key, "condition": condition, "action": action,
         "matching_rows": int(mask.sum()), "rows_pct": 100 * mask.mean()}
        for key, mask, condition, action in checks
    ])


def outlier_screen(training, splits, processed_splits):
    """Seçili alanların 1,5 IQR sınırlarını eğitimde öğrenir, gözlenen uç değerleri sayar."""
    # Başvuru/adet ve puan değişkenlerindeki uçlar gerçek öğrenci profilleri olabilir.
    fields = ["applications_sent", "github_repo_count", "github_avg_stars", "internship_duration_months",
              "english_exam_score", "portfolio_score", "project_quality_score"]
    q1, q3 = training[fields].quantile(0.25), training[fields].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    rows = []
    for name, frame in splits.items():
        for field in fields:
            observed = frame[field].dropna()
            filled = processed_splits[name][field].dropna()
            row = dict(split=name, field=field, training_q1=q1[field], training_q3=q3[field],
                       lower_fence=lower[field], upper_fence=upper[field])
            # Doldurulmuş alanlar da aynı eşikle ölçülür. Öğrenilecek gözlem yoksa sonuç belirsizdir.
            for suffix, values in [("", observed), ("_after", filled)]:
                row["observed" + suffix] = len(values)
                low, high = np.nan, np.nan
                if pd.notna(lower[field]):
                    low = int(values.lt(lower[field]).sum())
                    high = int(values.gt(upper[field]).sum())
                row["below" + suffix] = low
                row["above" + suffix] = high
                row["flagged_pct" + suffix] = 100*(low + high)/len(values) if len(values) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# Teslim kopyaları için doldurucuyu tüm eğitim verisine uydurur, testte yalnızca uygularız.
def export_processed(train, test):
    folder = OUTPUT / "03_preprocessing"
    folder.mkdir(parents=True, exist_ok=True)
    normalized = {"training": normalize(train), "test": normalize(test)}
    training = prepare_normalized(normalized["training"])
    numeric = training.drop(columns=TARGET).select_dtypes("number").columns
    imputer = numeric_imputer().fit(training[numeric])
    fill_values = pd.DataFrame({"yontem": "Eğitim medyanı", "egitim_parametresi": imputer.statistics_}, index=numeric)
    fill_values.loc[STARS] = ["Repo yoksa 0; varsa repo ağırlıklı ortalama", imputer.rates_[STARS]]
    fill_values.loc[TOTAL] = ["Repo sayısı × repo başına yıldız", imputer.rates_[STARS]]
    fill_values.loc[MONTHS] = ["Staj sayısı × staj başına ay", imputer.rates_[MONTHS]]
    fill_values.loc[OPEN] = ["Repo grubu ortalaması; görülmeyen grupta eğitim ortalaması", np.nan]
    # İzlenebilirlik tablosunda yeni sütunların nasıl üretildiğini belirt.
    for role, field in ROLE_SKILLS.items():
        fill_values.loc[role_column(role), "yontem"] = f"{role} için {field} − coding_score, diğer rollerde 0; eksik farkta eğitim medyanı"
    for field in SENTIMENT_COLUMNS:
        fill_values.loc[field] = ["Mentor yorumundan sabit ifade sözlüğüyle hesaplanır", np.nan]
    for field in SCORE_INPUTS:
        fill_values.loc[field] = ["Yardımcı Ridge: " + ", ".join(SCORE_INPUTS[field]), np.nan]
    imputer.group_means_.to_csv(folder / "open_source_group_means.csv")
    cleaned, records, ledgers, rules = {}, [], [], []
    for name, raw in [("training", train), ("test", test)]:
        clean = training if name == "training" else prepare_normalized(normalized[name])
        transformed = pd.DataFrame(imputer.transform(clean[numeric]),
                                   columns=imputer.get_feature_names_out(), index=clean.index)
        cleaned[name] = pd.concat([clean.drop(columns=numeric), transformed], axis=1)
        result = cleaned[name]
        if not result[ID].equals(normalized[name][ID]) or result.isna().any().any():
            raise ValueError(f"{name}: öğrenci sırası veya doldurma kontrolü başarısız.")
        if TARGET in raw and not result[TARGET].equals(normalized[name][TARGET]):
            raise ValueError("Eğitim hedefi işleme sırasında değişti.")
        ledgers.append(field_quality(raw, normalized[name], clean, result, fill_values).assign(split=name))
        rules.append(audit_rules(raw, normalized[name], clean).assign(split=name))
        cleaned[name].to_csv(folder / f"{name}.csv", index=False)
        profile_fields = raw.columns.drop([ID, TARGET], errors="ignore")
        # Boyutu aynı satır sonu, UTF-8 kodlama, başlık ve indeks ayarlarıyla ölçeriz.
        csv_bytes = [len(frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))
                     for frame in (raw, result)]
        records.append(dict(split=name, rows=len(raw), rows_after=len(result),
                            predictors_before=len(profile_fields),
                            predictors_after=len(result.columns.drop([ID, TARGET], errors="ignore")),
                            duplicate_profiles_before=int(raw[profile_fields].duplicated().sum()),
                            duplicate_profiles_after=int(result[profile_fields].duplicated().sum()),
                            csv_bytes_before=csv_bytes[0], csv_bytes_after=csv_bytes[1],
                            missing_before=raw.isna().sum().sum(),
                            missing_after=cleaned[name].isna().sum().sum(),
                            flagged_conflicts=int(clean.internship_conflict.sum()),
                            rows_with_missing_before=int(raw.isna().any(axis=1).sum()),
                            structural_zero=int(ledgers[-1]["structural_zero"].sum()),
                            numeric_imputed=int(ledgers[-1]["numeric_imputed"].sum())))
    pd.concat(ledgers, ignore_index=True).to_csv(folder / "field_quality.csv", index=False)
    pd.concat(rules, ignore_index=True).to_csv(folder / "quality_rules.csv", index=False)
    screen = outlier_screen(normalized["training"], normalized, cleaned)
    screen.to_csv(folder / "outlier_screen.csv", index=False)
    # Kalite tablosu ve canlı grafik aynı sayılardan üretilir.
    quality = pd.DataFrame(records)
    # Bunlar yedi alandaki sınır dışı hücrelerdir; aynı öğrenci birden fazla kez sayılabilir.
    for suffix, stage in [("", "before"), ("_after", "after")]:
        totals = screen.groupby("split")[["below" + suffix, "above" + suffix]].sum(min_count=1)
        quality["iqr_flagged_cells_" + stage] = quality["split"].map(totals.sum(axis=1, min_count=1))
    quality.to_csv(folder / "quality_comparison.csv", index=False)
    fig, (ax, dist) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    display_quality = quality.set_index("split").rename(index={"training": "Eğitim", "test": "Test"})
    display_quality[["missing_before", "missing_after"]].rename(
        columns={"missing_before": "Önce", "missing_after": "Sonra"}).plot.bar(ax=ax, rot=0)
    ax.set(xlabel="", ylabel="Eksik hücre", title="Doldurma öncesi ve sonrası")
    for bars in ax.containers:
        ax.bar_label(bars, padding=3)
    ax.set_ylim(0, max(1, quality["missing_before"].max() * 1.15))
    # İki histogram aynı aylık aralıklarda öğrenci sayısını karşılaştırır.
    months = "internship_duration_months"
    original, filled = normalized["training"][months].dropna(), cleaned["training"][months]
    bins = np.histogram_bin_edges(filled, bins="auto")
    dist.hist(filled, bins=bins, color="#b1d5d2", label="Doldurma sonrası")
    dist.hist(original, bins=bins, histtype="step", linewidth=1.7, color="#243e56", label="Kaydedilmiş süre")
    dist.set(xlabel="Süre (ay)", ylabel="Eğitim öğrencisi", title="Staj süresinde doldurmanın etkisi")
    dist.legend()
    plt.show()
    return quality, cleaned["training"], cleaned["test"], fill_values
