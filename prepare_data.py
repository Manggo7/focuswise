"""Langkah 1: proses dataset 10.000 respons untuk model distraksi digital.

Input : data/raw_distraction_10k.csv (Mendeley Data, DOI 10.17632/thjkkj45fg.1)
Output: data/dataset.csv dan model/persiapan_data.json

Pola jawaban identik TIDAK dihapus. Tanpa ID responden, baris dengan jawaban
sama tidak dapat dipastikan sebagai pengiriman ganda; pola yang sama juga
bisa diberikan oleh responden yang berbeda.
"""
import json
from pathlib import Path

import pandas as pd

from config import FEATURES, FEATURE_KEYS, RAW_FILE, PROCESSED_FILE, score_distraction


def main():
    raw_path = Path(RAW_FILE)
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {raw_path}")

    raw = pd.read_csv(raw_path)
    required = [item["source_column"] for item in FEATURES.values()]
    required += ["Productivity_Rating", "Age_Group", "Main_Purpose"]
    missing_columns = [col for col in required if col not in raw.columns]
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_columns}")

    processed = pd.DataFrame(index=raw.index)
    for key, feature in FEATURES.items():
        source_col = feature["source_column"]
        mapped = raw[source_col].map(feature["mapping"])
        if mapped.isna().any():
            unknown = raw.loc[mapped.isna(), source_col].dropna().unique().tolist()
            raise ValueError(f"Ada kategori belum dipetakan pada {source_col}: {unknown}")
        processed[key] = mapped.astype(int)

    productivity = pd.to_numeric(raw["Productivity_Rating"], errors="coerce")
    if productivity.isna().any() or not productivity.between(1, 5).all():
        raise ValueError("Productivity_Rating harus berisi angka 1 sampai 5.")

    # Kolom berikut hanya untuk pemeriksaan/validasi deskriptif; tidak digunakan
    # sebagai fitur model agar produktivitas tidak bocor ke proses clustering.
    processed["produktivitas"] = productivity.astype(int)
    processed["kelompok_usia"] = raw["Age_Group"].astype(str)
    processed["tujuan_utama"] = raw["Main_Purpose"].astype(str)
    processed["skor_distraksi"] = score_distraction(processed).round(4)

    # Tidak membuang baris duplikat: dataset tidak menyediakan ID anonim
    # yang dapat membedakan responden dengan pola jawaban yang sama.
    duplicate_excess = int(raw.duplicated().sum())
    unique_patterns = int(len(raw.drop_duplicates()))

    output = Path(PROCESSED_FILE)
    output.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output, index=False)

    metadata = {
        "source_file": RAW_FILE,
        "source_doi": "10.17632/thjkkj45fg.1",
        "n_responses": int(len(raw)),
        "n_unique_full_row_patterns": unique_patterns,
        "repeated_full_row_excess": duplicate_excess,
        "duplicate_policy": "Tidak dihapus; tidak tersedia ID responden untuk memastikan duplikasi pengiriman.",
        "model_features": FEATURE_KEYS,
        "excluded_from_model": ["produktivitas", "kelompok_usia", "tujuan_utama"],
        "missing_values_in_processed_features": int(processed[FEATURE_KEYS].isna().sum().sum()),
    }
    Path("model").mkdir(exist_ok=True)
    with open("model/persiapan_data.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"Selesai: {len(processed):,} respons disimpan ke {output}")
    print(f"Pola baris lengkap unik: {unique_patterns:,}")
    print(f"Kemunculan ulang pola baris lengkap: {duplicate_excess:,}")
    print("Fitur model:", ", ".join(FEATURE_KEYS))


if __name__ == "__main__":
    main()
