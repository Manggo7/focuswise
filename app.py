import json
import uuid
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    CONTEXT_QUESTIONS,
    CONTEXT_QUESTIONS_BY_FEATURE,
    FEATURES,
    FEATURE_KEYS,
    FREQUENCY_OPTIONS,
    LABELED_FILE,
    MODEL_FILE,
    TOTAL_SURVEY_QUESTIONS,
    score_distraction,
)
from simpan_data import simpan_isian

st.set_page_config(page_title="FocusWise", page_icon="🎯", layout="wide")

st.markdown(
    """
    <style>
      .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
      .hero {padding: 1.1rem 1.2rem; border-radius: 14px; background: rgba(100, 130, 180, .10);}
      .muted {color: #6b7280; font-size: .92rem;}
      @media (max-width: 640px) {
        .block-container {padding: 1.2rem .85rem 2rem .85rem;}
        h1 {font-size: 1.8rem !important;}
      }
      div.st-key-tombol_analisis button {width: 100%; min-height: 3rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    model_path = Path(MODEL_FILE)
    map_path = Path("model/label_map.pkl")
    if not model_path.exists() or not map_path.exists():
        raise FileNotFoundError("Model belum tersedia. Jalankan python prepare_data.py lalu python train_model.py.")
    return joblib.load(model_path), joblib.load(map_path)


@st.cache_data
def load_data():
    path = Path(LABELED_FILE)
    if not path.exists():
        raise FileNotFoundError("Data berlabel belum tersedia. Jalankan proses persiapan dan training terlebih dahulu.")
    return pd.read_csv(path)


def build_recommendations(model_values, context_values):
    recommendations = []
    for key in FEATURE_KEYS:
        if int(model_values[key]) >= 3:
            recommendations.append((FEATURES[key]["name"], FEATURES[key]["tip"]))

    for key, value in context_values.items():
        if int(value) >= 3:
            question = CONTEXT_QUESTIONS[key]
            recommendations.append((question["name"], question["tip"]))

    # Prioritaskan saran untuk jawaban dengan tingkat frekuensi paling tinggi.
    return recommendations


def simpan_jawaban(key):
    st.session_state["jawaban_tersimpan"][key] = st.session_state[key]


def render_selectbox(label, options, help_text, key):
    # Streamlit menghapus nilai widget saat pindah halaman, jadi salinannya
    # disimpan terpisah lalu dikembalikan ketika halaman ini dibuka lagi.
    saved = st.session_state.setdefault("jawaban_tersimpan", {})
    if key not in st.session_state and key in saved:
        st.session_state[key] = saved[key]
    option_labels = [item[0] for item in options]
    selected = st.selectbox(
        label,
        options=option_labels,
        index=None,
        placeholder="Pilih jawaban...",
        help=help_text,
        key=key,
        on_change=simpan_jawaban,
        args=(key,),
    )
    label_to_value = {option_label: value for option_label, value in options}
    return label_to_value.get(selected)


try:
    model, label_map = load_model()
    data = load_data()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.code("python prepare_data.py\npython train_model.py\nstreamlit run app.py")
    st.stop()

st.title("🎯 FocusWise")
st.caption("AI-Based Digital Distraction Detector")
st.markdown(
    f"""
    <div class="hero">
      <b>Kenali pola penggunaan HP yang berpotensi mengganggu fokus belajar.</b><br>
      Jawab {TOTAL_SURVEY_QUESTIONS} pertanyaan untuk memperoleh indeks distraksi digital,
      kategori relatif, gambaran kebiasaan saat belajar, dan saran yang lebih relevan.
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Hasil FocusWise merupakan alat refleksi berdasarkan jawaban survei. Aplikasi tidak membaca aktivitas HP secara langsung dan bukan alat diagnosis klinis."
)

st.markdown("### Tentang kuesioner")
first, second = st.columns(2)
first.metric("Pertanyaan total", TOTAL_SURVEY_QUESTIONS)
second.metric("Input yang digunakan model AI", len(FEATURE_KEYS))
st.caption(
    "Empat pertanyaan inti digunakan untuk menghitung indeks dan kategori AI karena sesuai dengan variabel dataset training. "
    "Delapan pertanyaan tambahan digunakan untuk memahami situasi belajar dan menyesuaikan rekomendasi; "
    "keduanya tidak dimasukkan ke model karena dataset training tidak memiliki variabel yang setara."
)

model_answers = {}
context_answers = {}
question_number = 1

with st.container(border=True):
    st.subheader("Kuesioner Kebiasaan Digital")
    st.caption("Jawab berdasarkan kebiasaanmu dalam 7 hari terakhir agar jawaban lebih konsisten.")

    for section_number, feature_key in enumerate(FEATURE_KEYS, start=1):
        feature = FEATURES[feature_key]
        st.markdown(f"#### Bagian {section_number}. {feature['short_name']}")
        st.caption(feature["help"])

        model_answers[feature_key] = render_selectbox(
            f"{question_number}. {feature['question']}  ·  Input model AI",
            feature["options"],
            feature["help"],
            key=f"core_{feature_key}",
        )
        question_number += 1

        extra_keys = CONTEXT_QUESTIONS_BY_FEATURE[feature_key]
        columns = st.columns(2)
        for extra_index, context_key in enumerate(extra_keys):
            question = CONTEXT_QUESTIONS[context_key]
            with columns[extra_index]:
                context_answers[context_key] = render_selectbox(
                    f"{question_number}. {question['question']}  ·  Pertanyaan tambahan",
                    FREQUENCY_OPTIONS,
                    question["help"],
                    key=f"context_{context_key}",
                )
            question_number += 1
        st.divider()


    submitted = st.button("Analisis kebiasaan digital", type="primary", key="tombol_analisis", use_container_width=True)

    st.caption("Jawaban disimpan secara anonim.")

if submitted:
    unanswered = []
    for key in FEATURE_KEYS:
        if model_answers[key] is None:
            unanswered.append(FEATURES[key]["name"])
    for key, value in context_answers.items():
        if value is None:
            unanswered.append(CONTEXT_QUESTIONS[key]["name"])

    if unanswered:
        st.warning(
            f"Masih ada {len(unanswered)} pertanyaan yang belum dijawab. Lengkapi seluruh {TOTAL_SURVEY_QUESTIONS} pertanyaan sebelum analisis."
        )
        st.write(", ".join(unanswered))
        st.session_state.pop("hasil_analisis", None)
    else:
        # Simpan jawaban yang dianalisis agar hasilnya tetap tampil.
        st.session_state["hasil_analisis"] = (dict(model_answers), dict(context_answers))

if "hasil_analisis" in st.session_state:
    saved_model, saved_context = st.session_state["hasil_analisis"]
    if (saved_model, saved_context) != (model_answers, context_answers):
        st.info("Jawaban sudah diubah. Klik tombol analisis lagi untuk memperbarui hasil.")
    model_answers, context_answers = saved_model, saved_context

    user = pd.DataFrame([{key: int(model_answers[key]) for key in FEATURE_KEYS}], columns=FEATURE_KEYS)
    score = float(score_distraction(user).iloc[0])
    predicted_cluster = int(model.predict([[score]])[0])
    category = label_map[predicted_cluster]
    percentile = float((data["skor_distraksi"] <= score).mean() * 100)
    color = CATEGORY_COLORS[category]

    # Disimpan setiap kali tombol analisis diklik.
    if submitted:
        id_sesi = st.session_state.setdefault("id_sesi", str(uuid.uuid4()))
        simpan_isian(id_sesi, model_answers, context_answers, score, category)

    st.divider()
    st.subheader("Hasil Analisis")
    first, second, third = st.columns(3)
    first.metric("Indeks distraksi digital", f"{score:.1f}/100")
    second.metric("Kategori relatif", category)
    third.metric("Persentil dataset", f"{percentile:.0f}%", help="Persentase respons pada dataset pelatihan dengan skor sama atau lebih rendah dari skormu.")

    category_description = {
        "Rendah": "Skormu berada pada kelompok rendah dalam dataset pembanding. Pertahankan pengaturan digital yang sudah membantu fokus.",
        "Sedang": "Skormu berada pada kelompok tengah. Beberapa kebiasaan digital dapat mulai diatur agar tidak terlalu sering memecah perhatian.",
        "Tinggi": "Skormu berada pada kelompok tinggi dalam dataset pembanding. Coba buat batas penggunaan dan kurangi gangguan saat melakukan tugas penting.",
    }
    st.markdown(
        f"<div style='padding:1rem;border-radius:12px;border-left:5px solid {color};background:{color}18'>"
        f"<b>Interpretasi: {category}</b><br>{category_description[category]}</div>",
        unsafe_allow_html=True,
    )
    st.caption("Kategori adalah pengelompokan relatif terhadap dataset pelatihan, bukan ambang universal atau diagnosis.")

    profile = data.loc[data["kategori"] == category, FEATURE_KEYS].mean()
    comparison = pd.DataFrame({
        "Indikator": [FEATURES[key]["short_name"] for key in FEATURE_KEYS],
        "Jawabanmu": [user.iloc[0][key] for key in FEATURE_KEYS],
        "Rata-rata kelompok": [profile[key] for key in FEATURE_KEYS],
    })

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.bar(
                comparison.melt(id_vars="Indikator", var_name="Pembanding", value_name="Skor (0–4)"),
                x="Indikator",
                y="Skor (0–4)",
                color="Pembanding",
                barmode="group",
                title="Profil jawaban dibanding kelompokmu",
                range_y=[0, 4],
            ).update_layout(margin=dict(l=15, r=15, t=60, b=70), legend=dict(orientation="h", y=-0.3)),
            use_container_width=True,
        )
    with right:
        histogram = px.histogram(
            data,
            x="skor_distraksi",
            color="kategori",
            category_orders={"kategori": CATEGORY_ORDER},
            color_discrete_map=CATEGORY_COLORS,
            nbins=24,
            title="Posisi skor terhadap respons dataset",
        )
        histogram.add_vline(x=score, line_dash="dash", line_color="#222222", annotation_text="Skormu")
        histogram.update_layout(xaxis_title="Indeks distraksi digital (0–100)", yaxis_title="Jumlah respons", margin=dict(l=15, r=15, t=60, b=50))
        st.plotly_chart(histogram, use_container_width=True)

    st.subheader("Pola tambahan saat belajar")
    context_summary = pd.DataFrame([
        {"Kebiasaan": CONTEXT_QUESTIONS[key]["name"], "Frekuensi (0–4)": int(value)}
        for key, value in context_answers.items()
    ]).sort_values("Frekuensi (0–4)", ascending=False)
    st.plotly_chart(
        px.bar(
            context_summary,
            x="Frekuensi (0–4)",
            y="Kebiasaan",
            orientation="h",
            range_x=[0, 4],
            title="Delapan kebiasaan tambahan yang kamu laporkan",
        ).update_layout(yaxis={"categoryorder": "total ascending"}, margin=dict(l=15, r=15, t=60, b=30)),
        use_container_width=True,
    )
    high_context = [
        CONTEXT_QUESTIONS[key]["name"]
        for key, value in context_answers.items()
        if int(value) >= 3
    ]
    if high_context:
        st.markdown("**Kebiasaan yang cukup sering muncul:**")
        for item in high_context:
            st.markdown(f"- {item}")
    else:
        st.success("Pada delapan pertanyaan tambahan, kamu tidak melaporkan kebiasaan yang sering atau sangat sering.")

    st.subheader("💡 Saran berdasarkan jawabanmu")
    suggestions = build_recommendations(model_answers, context_answers)
    if suggestions:
        seen = set()
        for title, tip in suggestions:
            if title in seen:
                continue
            seen.add(title)
            st.markdown(f"**{title}:** {tip}")
    else:
        st.success("Tidak ada indikator yang berada pada dua tingkat tertinggi. Pertahankan kebiasaan yang sudah berjalan baik.")

    with st.expander("Bagaimana indeks dan kategori dihitung?"):
        st.markdown(
            """
            1. Empat pertanyaan inti dipetakan ke skala ordinal 0–4.
            2. Indeks dihitung dari rata-rata empat indikator inti, lalu dikonversi ke skala 0–100.
            3. Model K-Means yang dilatih pada indeks 10.000 respons mengelompokkan skor menjadi tiga cluster.
            4. Cluster diberi label Rendah, Sedang, dan Tinggi berdasarkan urutan pusat cluster.
            5. Delapan pertanyaan tambahan tidak mengubah prediksi K-Means; jawaban tersebut dipakai untuk menampilkan pola dan saran yang lebih kontekstual.

            Semua indikator inti diberi bobot sama. Kategori bersifat relatif terhadap dataset yang digunakan.
            """
        )
        st.write(
            "Dataset pelatihan merupakan survei multi-kelompok usia, bukan sampel mahasiswa Indonesia secara khusus. "
            "Karena itu, hasil perlu divalidasi lagi dengan responden mahasiswa Indonesia sebelum dipakai untuk kesimpulan umum."
        )

with st.expander("Sumber data dan batasan penelitian"):
    st.markdown(
        "**Dataset utama model:** Alveera Shaikh (2026), *Mobile Usage and Productivity Impact Dataset*, "
        "10.000 respons survei, https://data.mendeley.com/datasets/thjkkj45fg/1. "
        "Dataset berisi screen time, frekuensi mengecek HP, persepsi distraksi, pengelolaan notifikasi, dan rating produktivitas."
    )
    st.markdown(
        "**Referensi pendukung PMPU:** Gao dkk. (2024), *Data for developing computerized adaptive testing of problematic mobile phone use*, "
        "https://zenodo.org/records/10625336. "
        "Studi tersebut mengukur problematic mobile phone use dengan beberapa instrumen psikologis berbahasa Mandarin; "
        "konstruk ini berkaitan dengan, tetapi tidak sama dengan, distraksi digital yang diukur pada aplikasi ini."
    )
    st.markdown(
        "**Batasan:** data berupa laporan diri; dataset utama mencakup beberapa kelompok usia; terdapat pola jawaban lengkap yang berulang; "
        "empat pertanyaan inti mengikuti kategori variabel dataset; delapan pertanyaan tambahan merupakan pertanyaan kontekstual yang belum divalidasi secara psikometrik; "
        "dan seluruh pertanyaan versi Bahasa Indonesia perlu diuji kembali pada responden lokal."
    )
