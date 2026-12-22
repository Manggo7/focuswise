"""Langkah 2: latih K-Means pada indeks komposit distraksi digital.

K-Means dilatih pada satu fitur komposit 0-100 yang dibentuk dari rata-rata
empat indikator ordinal (0-4). k=3 dipakai agar aplikasi menampilkan tiga
kelompok yang mudah dipahami; bukan klaim bahwa k=3 paling optimal secara
statistik. Skrip juga menguji kandidat k=2..6.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from config import (
    CATEGORY_ORDER,
    EVALUATION_FILE,
    FEATURE_KEYS,
    LABELED_FILE,
    MODEL_FILE,
    PROCESSED_FILE,
    FINAL_K,
)

RANDOM_STATE = 42
BOOTSTRAP_RUNS = 100


def main():
    source = Path(PROCESSED_FILE)
    if not source.exists():
        raise FileNotFoundError("Jalankan 'python prepare_data.py' terlebih dahulu.")

    data = pd.read_csv(source)
    if data.empty:
        raise ValueError("Dataset hasil preprocessing kosong.")
    if data[FEATURE_KEYS].isna().any().any():
        raise ValueError("Masih ada nilai kosong pada fitur model.")

    scores = data["skor_distraksi"].to_numpy(dtype=float).reshape(-1, 1)
    if len(np.unique(scores)) < FINAL_K:
        raise ValueError("Variasi skor tidak cukup untuk membentuk tiga cluster.")

    # Evaluasi beberapa jumlah cluster. k=3 dipilih untuk UI tiga tingkat.
    candidate_results = []
    for k in range(2, 7):
        candidate = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = candidate.fit_predict(scores)
        silhouette = float(silhouette_score(scores, labels))
        candidate_results.append({
            "k": k,
            "inertia": float(candidate.inertia_),
            "silhouette": silhouette,
        })
        print(f"k={k}: inertia={candidate.inertia_:.2f}, silhouette={silhouette:.3f}")

    model = KMeans(n_clusters=FINAL_K, random_state=RANDOM_STATE, n_init=50)
    data["cluster"] = model.fit_predict(scores)

    # Label diurutkan berdasarkan titik pusat skor: rendah ke tinggi.
    center_order = np.argsort(model.cluster_centers_.ravel())
    label_map = {
        int(cluster_id): CATEGORY_ORDER[position]
        for position, cluster_id in enumerate(center_order)
    }
    data["kategori"] = data["cluster"].map(label_map)

    final_silhouette = float(silhouette_score(scores, model.labels_))

    # Stabilitas: latih ulang pada bootstrap sample lalu prediksi seluruh skor.
    # ARI membandingkan kesesuaian kelompok tanpa dipengaruhi nomor cluster.
    rng = np.random.default_rng(RANDOM_STATE)
    bootstrap_ari = []
    n = len(scores)
    for seed in range(BOOTSTRAP_RUNS):
        indices = rng.integers(0, n, size=n)
        bootstrap_model = KMeans(
            n_clusters=FINAL_K,
            random_state=seed,
            n_init=20,
        ).fit(scores[indices])
        bootstrap_labels = bootstrap_model.predict(scores)
        bootstrap_ari.append(float(adjusted_rand_score(model.labels_, bootstrap_labels)))

    # Validasi eksternal sederhana: hubungan skor dengan rating produktivitas.
    rho, p_value = spearmanr(data["skor_distraksi"], data["produktivitas"])
    productivity_by_category = (
        data.groupby("kategori")["produktivitas"]
        .mean()
        .reindex(CATEGORY_ORDER)
        .round(4)
        .to_dict()
    )

    # Uji monotonisitas pada semua 5^4 kombinasi jawaban yang mungkin.
    import itertools
    combos = np.array(list(itertools.product(range(5), repeat=len(FEATURE_KEYS))), dtype=float)
    combo_scores = combos.mean(axis=1) * 25
    combo_clusters = model.predict(combo_scores.reshape(-1, 1))
    combo_categories = np.array([label_map[int(c)] for c in combo_clusters])
    category_number = {name: i for i, name in enumerate(CATEGORY_ORDER)}
    category_grid = np.array([category_number[name] for name in combo_categories]).reshape([5] * len(FEATURE_KEYS))
    monotonic_violations = 0
    for axis in range(len(FEATURE_KEYS)):
        monotonic_violations += int((np.diff(category_grid, axis=axis) < 0).sum())

    # Profil rata-rata per kategori.
    profile_rows = []
    for category in CATEGORY_ORDER:
        group = data[data["kategori"] == category]
        row = {"kategori": category, "jumlah_respons": int(len(group))}
        for feature in FEATURE_KEYS:
            row[feature] = float(group[feature].mean())
        row["skor_distraksi"] = float(group["skor_distraksi"].mean())
        row["produktivitas"] = float(group["produktivitas"].mean())
        profile_rows.append(row)
    profile = pd.DataFrame(profile_rows)

    model_dir = Path("model")
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(label_map, "model/label_map.pkl")
    profile.to_csv("model/profil_cluster.csv", index=False)
    data.to_csv(LABELED_FILE, index=False)

    # Grafik evaluasi kandidat k.
    ks = [item["k"] for item in candidate_results]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ks, y=[item["inertia"] for item in candidate_results],
        mode="lines+markers", name="Inertia",
    ))
    fig.add_trace(go.Scatter(
        x=ks, y=[item["silhouette"] for item in candidate_results],
        mode="lines+markers", name="Silhouette", yaxis="y2",
    ))
    fig.add_vline(x=FINAL_K, line_dash="dash", annotation_text="k=3 dipakai")
    fig.update_layout(
        title="Evaluasi kandidat jumlah cluster (berdasarkan indeks 0–100)",
        xaxis_title="Jumlah cluster (k)",
        yaxis={"title": "Inertia"},
        yaxis2={"title": "Silhouette", "overlaying": "y", "side": "right", "range": [0, 1]},
        legend={"orientation": "h", "y": -0.2},
    )
    fig.write_html("model/elbow_silhouette.html", include_plotlyjs="cdn")

    prep_path = Path("model/persiapan_data.json")
    preparation = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.exists() else {}
    sorted_centers = [float(model.cluster_centers_[i][0]) for i in center_order]
    decision_boundaries = [
        float((sorted_centers[i] + sorted_centers[i + 1]) / 2)
        for i in range(len(sorted_centers) - 1)
    ]
    evaluation = {
        "n_responses": int(n),
        "n_features": len(FEATURE_KEYS),
        "features": FEATURE_KEYS,
        "model_type": "KMeans pada indeks komposit 1 dimensi (0-100)",
        "k_final": FINAL_K,
        "k_selection_reason": "Tiga kategori dipilih untuk interpretasi antarmuka; k=3 bukan jumlah cluster dengan silhouette tertinggi.",
        "silhouette_k3": final_silhouette,
        "ari_bootstrap_mean": float(np.mean(bootstrap_ari)),
        "ari_bootstrap_min": float(np.min(bootstrap_ari)),
        "ari_bootstrap_p10": float(np.quantile(bootstrap_ari, 0.10)),
        "bootstrap_runs": BOOTSTRAP_RUNS,
        "spearman_score_productivity": float(rho),
        "spearman_p_value": float(p_value),
        "mean_productivity_by_category": productivity_by_category,
        "monotonicity_combinations_tested": int(len(combos)),
        "monotonicity_violations": monotonic_violations,
        "cluster_centers_sorted": sorted_centers,
        "decision_boundaries": decision_boundaries,
        "candidate_k": candidate_results,
        "duplicate_quality_note": preparation,
        "cronbach_alpha": None,
        "cronbach_alpha_note": "Tidak dihitung karena empat fitur adalah indikator perilaku yang berbeda, bukan butir dari satu skala psikometrik yang tervalidasi.",
        "limitations": [
            "Dataset pelatihan berasal dari survei multi-kelompok usia, bukan sampel mahasiswa Indonesia secara khusus.",
            "Semua indikator merupakan laporan diri, bukan data sensor pemakaian HP.",
            "Pola respons identik tidak dapat dipastikan sebagai duplikasi responden karena tidak tersedia ID responden.",
            "Indeks dan kategori adalah alat refleksi relatif terhadap dataset, bukan diagnosis atau ambang klinis.",
        ],
    }
    with open(EVALUATION_FILE, "w", encoding="utf-8") as file:
        json.dump(evaluation, file, ensure_ascii=False, indent=2)

    # Ringkasan teks agar hasil training mudah dikutip dalam laporan proyek.
    report_lines = [
        "HASIL EVALUASI MODEL FOCUSWISE",
        "=" * 36,
        f"Jumlah respons: {n:,}".replace(",", "."),
        f"Pola baris lengkap unik: {preparation.get('n_unique_full_row_patterns', 'n/a')}",
        f"Kemunculan ulang pola baris lengkap: {preparation.get('repeated_full_row_excess', 'n/a')}",
        "Fitur: durasi layar, frekuensi cek HP, persepsi distraksi, pengelolaan notifikasi.",
        "Skor: rata-rata empat fitur ordinal (0-4) x 25; K-Means diterapkan pada skor 0-100.",
        f"k final: {FINAL_K} (dipilih agar UI menampilkan tiga kategori; bukan silhouette tertinggi).",
        f"Silhouette k=3: {final_silhouette:.3f}",
        f"ARI bootstrap rata-rata: {np.mean(bootstrap_ari):.3f}",
        f"ARI bootstrap minimum: {np.min(bootstrap_ari):.3f}",
        f"Korelasi Spearman skor vs produktivitas: {rho:+.3f}",
        f"Monotonicity violations: {monotonic_violations} dari {len(combos)} kombinasi.",
        "",
        "KANDIDAT k",
    ]
    for item in candidate_results:
        report_lines.append(
            f"k={item['k']}: inertia={item['inertia']:.2f}; silhouette={item['silhouette']:.3f}"
        )
    report_lines.extend(["", "DISTRIBUSI KATEGORI"])
    category_counts = data["kategori"].value_counts().reindex(CATEGORY_ORDER)
    for category in CATEGORY_ORDER:
        count = int(category_counts[category])
        report_lines.append(f"{category}: {count:,} ({count / n * 100:.1f}%)".replace(",", "."))
    report_lines.extend(["", "RATA-RATA PRODUKTIVITAS (SKALA 1-5)"])
    for category, value in productivity_by_category.items():
        report_lines.append(f"{category}: {value:.2f}")
    report_lines.extend([
        "",
        "BATASAN",
        "- Dataset multi-kelompok usia, bukan khusus mahasiswa Indonesia.",
        "- Data merupakan laporan diri; bukan data sensor perangkat.",
        "- Pola jawaban identik tidak dihapus karena tidak ada ID responden.",
        "- Korelasi produktivitas bersifat asosiasi, bukan kausalitas.",
        "- Kategori adalah pengelompokan relatif, bukan diagnosis atau cutoff universal.",
        "- Dataset Zenodo/PMPU dipertahankan sebagai referensi, bukan training model distraksi.",
    ])
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "hasil_evaluasi_model.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )

    print("\nDistribusi kategori:")
    print(data["kategori"].value_counts().reindex(CATEGORY_ORDER).to_string())
    print("\nRingkasan evaluasi:")
    print(json.dumps({k: evaluation[k] for k in [
        "silhouette_k3", "ari_bootstrap_mean", "ari_bootstrap_min",
        "spearman_score_productivity", "monotonicity_violations",
    ]}, indent=2))
    print("\nModel tersimpan:", MODEL_FILE)
    print("Data berlabel tersimpan:", LABELED_FILE)


if __name__ == "__main__":
    main()
