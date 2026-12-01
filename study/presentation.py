"""Variable Explorer için sözlük, konsol için kısa ve aynı kaynaktan gelen önizlemeler."""
import pandas as pd


# Açıklamaları sonuçların gerçek boyutlarıyla eşleştirir; büyük tabloların ilk satırlarını basarız.
def present(namespace, descriptions, previous=None):
    records = []
    for name, description in descriptions.items():
        value = namespace[name]
        shape = getattr(value, "shape", None)
        records.append({"değişken": name, "tür": type(value).__name__,
                        "boyut": str(shape) if shape is not None else "—", "açıklama": description})
        print(f"\n{name} — {description}")
        if isinstance(value, (pd.DataFrame, pd.Series)):
            print(value.head(5).to_string(max_cols=7) if isinstance(value, pd.DataFrame)
                  else value.head(5).to_string())
        else:
            print(value)
    current = pd.DataFrame(records)
    if previous is None:
        return current
    # Spyder hücresini yeniden çalıştırmak sözlükte aynı değişkeni iki kez göstermesin.
    return pd.concat([previous, current], ignore_index=True).drop_duplicates(
        "değişken", keep="last", ignore_index=True)
