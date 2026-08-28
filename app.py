import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Meme Kanseri Teşhis Demosu", page_icon="🩺", layout="wide")

FEATURE_ORDER = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension"
]

FEATURE_STATS = {
    "mean radius": {
        "min": 6.981,
        "max": 28.11,
        "mean": 14.1273
    },
    "mean texture": {
        "min": 9.71,
        "max": 39.28,
        "mean": 19.2896
    },
    "mean perimeter": {
        "min": 43.79,
        "max": 188.5,
        "mean": 91.969
    },
    "mean area": {
        "min": 143.5,
        "max": 2501.0,
        "mean": 654.8891
    },
    "mean smoothness": {
        "min": 0.0526,
        "max": 0.1634,
        "mean": 0.0964
    },
    "mean compactness": {
        "min": 0.0194,
        "max": 0.3454,
        "mean": 0.1043
    },
    "mean concavity": {
        "min": 0.0,
        "max": 0.4268,
        "mean": 0.0888
    },
    "mean concave points": {
        "min": 0.0,
        "max": 0.2012,
        "mean": 0.0489
    },
    "mean symmetry": {
        "min": 0.106,
        "max": 0.304,
        "mean": 0.1812
    },
    "mean fractal dimension": {
        "min": 0.05,
        "max": 0.0974,
        "mean": 0.0628
    },
    "radius error": {
        "min": 0.1115,
        "max": 2.873,
        "mean": 0.4052
    },
    "texture error": {
        "min": 0.3602,
        "max": 4.885,
        "mean": 1.2169
    },
    "perimeter error": {
        "min": 0.757,
        "max": 21.98,
        "mean": 2.8661
    },
    "area error": {
        "min": 6.802,
        "max": 542.2,
        "mean": 40.3371
    },
    "smoothness error": {
        "min": 0.0017,
        "max": 0.0311,
        "mean": 0.007
    },
    "compactness error": {
        "min": 0.0023,
        "max": 0.1354,
        "mean": 0.0255
    },
    "concavity error": {
        "min": 0.0,
        "max": 0.396,
        "mean": 0.0319
    },
    "concave points error": {
        "min": 0.0,
        "max": 0.0528,
        "mean": 0.0118
    },
    "symmetry error": {
        "min": 0.0079,
        "max": 0.079,
        "mean": 0.0205
    },
    "fractal dimension error": {
        "min": 0.0009,
        "max": 0.0298,
        "mean": 0.0038
    },
    "worst radius": {
        "min": 7.93,
        "max": 36.04,
        "mean": 16.2692
    },
    "worst texture": {
        "min": 12.02,
        "max": 49.54,
        "mean": 25.6772
    },
    "worst perimeter": {
        "min": 50.41,
        "max": 251.2,
        "mean": 107.2612
    },
    "worst area": {
        "min": 185.2,
        "max": 4254.0,
        "mean": 880.5831
    },
    "worst smoothness": {
        "min": 0.0712,
        "max": 0.2226,
        "mean": 0.1324
    },
    "worst compactness": {
        "min": 0.0273,
        "max": 1.058,
        "mean": 0.2543
    },
    "worst concavity": {
        "min": 0.0,
        "max": 1.252,
        "mean": 0.2722
    },
    "worst concave points": {
        "min": 0.0,
        "max": 0.291,
        "mean": 0.1146
    },
    "worst symmetry": {
        "min": 0.1565,
        "max": 0.6638,
        "mean": 0.2901
    },
    "worst fractal dimension": {
        "min": 0.055,
        "max": 0.2075,
        "mean": 0.0839
    }
}

MALIGNANT_EXAMPLE = {
    "mean radius": 17.325,
    "mean texture": 21.46,
    "mean perimeter": 114.2,
    "mean area": 932.0,
    "mean smoothness": 0.1022,
    "mean compactness": 0.1324,
    "mean concavity": 0.1513,
    "mean concave points": 0.0863,
    "mean symmetry": 0.1899,
    "mean fractal dimension": 0.0616,
    "radius error": 0.5472,
    "texture error": 1.1025,
    "perimeter error": 3.6795,
    "area error": 58.455,
    "smoothness error": 0.0062,
    "compactness error": 0.0286,
    "concavity error": 0.0371,
    "concave points error": 0.0142,
    "symmetry error": 0.0177,
    "fractal dimension error": 0.0037,
    "worst radius": 20.59,
    "worst texture": 28.945,
    "worst perimeter": 138.0,
    "worst area": 1303.0,
    "worst smoothness": 0.1434,
    "worst compactness": 0.3564,
    "worst concavity": 0.4049,
    "worst concave points": 0.182,
    "worst symmetry": 0.3103,
    "worst fractal dimension": 0.0876
}

BENIGN_EXAMPLE = {
    "mean radius": 12.2,
    "mean texture": 17.39,
    "mean perimeter": 78.18,
    "mean area": 458.4,
    "mean smoothness": 0.0908,
    "mean compactness": 0.0753,
    "mean concavity": 0.0371,
    "mean concave points": 0.0234,
    "mean symmetry": 0.1714,
    "mean fractal dimension": 0.0615,
    "radius error": 0.2575,
    "texture error": 1.108,
    "perimeter error": 1.851,
    "area error": 19.63,
    "smoothness error": 0.0065,
    "compactness error": 0.0163,
    "concavity error": 0.0184,
    "concave points error": 0.0091,
    "symmetry error": 0.0191,
    "fractal dimension error": 0.0028,
    "worst radius": 13.35,
    "worst texture": 22.82,
    "worst perimeter": 86.92,
    "worst area": 547.4,
    "worst smoothness": 0.1254,
    "worst compactness": 0.1698,
    "worst concavity": 0.1412,
    "worst concave points": 0.0743,
    "worst symmetry": 0.2687,
    "worst fractal dimension": 0.0771
}

GROUPS = {
    "Ortalama (mean) değerler": [f for f in FEATURE_ORDER if f.startswith("mean ")],
    "Standart hata (error) değerleri": [f for f in FEATURE_ORDER if f.endswith(" error")],
    "En kötü (worst) değerler": [f for f in FEATURE_ORDER if f.startswith("worst ")],
}


@st.cache_resource
def load_model():
    model = joblib.load("models/en_iyi_model.joblib")
    feature_names = joblib.load("models/feature_names.joblib")
    return model, feature_names


def init_state():
    if "values" not in st.session_state:
        st.session_state.feat_values = {f: FEATURE_STATS[f]["mean"] for f in FEATURE_ORDER}


def load_example(example: dict):
    for f in FEATURE_ORDER:
        st.session_state.feat_values[f] = example[f]


st.title("🩺 Meme Kanseri Teşhis Demosu")
st.caption(
    "Wisconsin Diagnostic Breast Cancer (WDBC) veri setiyle eğitilmiş bir sınıflandırma modelinin "
    "canlı demosu — hücre çekirdeği ölçümlerinden tümörün iyi huylu mu kötü huylu mu olduğunu tahmin eder."
)
st.warning(
    "⚠️ Bu bir portföy/eğitim projesidir, gerçek bir tıbbi teşhis aracı değildir ve klinik "
    "karar alma amacıyla kullanılmamalıdır.",
    icon="⚠️",
)

try:
    model, feature_names = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False
    st.error(
        "Model dosyaları bulunamadı. `models/en_iyi_model.joblib` ve "
        "`models/feature_names.joblib` dosyalarının bu Space'e yüklendiğinden emin ol."
    )

init_state()

col_a, col_b, col_c = st.columns(3)
with col_a:
    if st.button("Örnek kötü huylu (malignant) hasta yükle"):
        load_example(MALIGNANT_EXAMPLE)
with col_b:
    if st.button("Örnek iyi huylu (benign) hasta yükle"):
        load_example(BENIGN_EXAMPLE)
with col_c:
    if st.button("Ortalama değerlere sıfırla"):
        load_example({f: FEATURE_STATS[f]["mean"] for f in FEATURE_ORDER})

st.divider()

tabs = st.tabs(list(GROUPS.keys()))
for tab, (group_name, feats) in zip(tabs, GROUPS.items()):
    with tab:
        cols = st.columns(2)
        for i, feat in enumerate(feats):
            s = FEATURE_STATS[feat]
            with cols[i % 2]:
                st.session_state.feat_values[feat] = st.slider(
                    feat,
                    min_value=float(s["min"]),
                    max_value=float(s["max"]),
                    value=float(st.session_state.feat_values[feat]),
                    key=f"slider_{feat}",
                )

st.divider()

if st.button("Tahmin Et", type="primary", disabled=not model_loaded):
    row = pd.DataFrame([[st.session_state.feat_values[f] for f in feature_names]], columns=feature_names)
    pred = model.predict(row)[0]
    proba_benign = model.predict_proba(row)[0, 1]

    label = "İyi huylu (benign)" if pred == 1 else "Kötü huylu (malignant)"
    color = "green" if pred == 1 else "red"

    st.markdown(f"### Tahmin: :{color}[{label}]")
    st.metric("İyi huylu (benign) olma olasılığı", f"%{proba_benign * 100:.1f}")
    st.progress(float(proba_benign))
