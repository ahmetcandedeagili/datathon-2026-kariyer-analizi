"""Alan kuralları, eğitimden öğrenilen doldurma ve kalite karşılaştırması."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from .data import CATEGORIES, ID, OUTPUT, TARGET, TEXT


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
    # Sabit belirteç, eksik kategori veya metinle de işlem yapılabilmesini sağlar.
    for col in CATEGORIES + [TEXT]:
        out[col] = out[col].fillna("(unknown)")
    return out


# Sayısal alanların medyanını öğrenir, eksiklik görülen alanlara gösterge ekleriz.
class ProfileImputer(SimpleImputer):
    def fit(self, X, y=None):
        super().fit(X, y)
        # Staj süresini, staj sayısı pozitif ve süresi bilinen öğrencilerin medyanıyla doldururuz.
        months = "internship_duration_months"
        observed = X.loc[X["internship_count"].gt(0), months].dropna()
        if not observed.empty:
            self.statistics_[X.columns.get_loc(months)] = observed.median()
        return self


# Aynı yapı hem veri dışa aktarımında hem doğrulama bölümlerinde yeniden kurulabilir.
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
            "structural_zero": rule_filled if field == "internship_duration_months" else 0,
            "text_placeholder": rule_filled if field in CATEGORIES + [TEXT] else 0,
            "numeric_imputed": imputed, "training_fill_value": fill_values.get(field) if imputed else None,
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
         "Staj sayısı pozitif ve süre eksik.", "Staj yapan eğitim öğrencilerinin süre medyanını kullan."),
        ("zero_stints_positive_months", prepared["internship_conflict"].eq(1),
         "Staj sayısı sıfır ve kayıtlı süre pozitif.", "Kaynak süreyi koru, çelişki göstergesi ekle."),
        ("positive_stints_zero_months", count.gt(0) & months.eq(0),
         "Staj sayısı pozitif ve kayıtlı süre sıfır.", "Bir aydan kısa staj mümkün; kaydı koru."),
        ("github_both_missing", stars_missing & contributions_missing,
         "Ortalama yıldız ve açık kaynak katkısı birlikte eksik.", "İki alanı eğitim medyanlarıyla doldur."),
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
    fill_values = pd.Series(imputer.statistics_, index=numeric)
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
