"""
Streamlit deployment for the Mobile Price Prediction model.
Loads the artifact persisted in Section 7 of 16.ipynb (model + scaler + feature order)
and serves a form that accepts raw, human-readable feature values, applies the same
encoding used at training time, and returns the predicted price_range.

Run with:  streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

ARTIFACT_PATH = "mobile_price_model.joblib"

PRICE_RANGE_LABELS = {
    0: "0: Low cost",
    1: "1: Medium cost",
    2: "2: High cost",
    3: "3: Very high cost",
}

EXAMPLE_PHONE = {
    "battery_power": 1798, "clock_speed": 2.6, "fc": 12, "int_memory": 58,
    "m_dep": 0.5, "n_cores": 8, "pc": 18, "px_height": 1412, "px_width": 1866,
    "ram": 3616, "sc_h": 17, "sc_w": 9, "talk_time": 15,
    "mobile_wt": "High", "blue": "Yes", "dual_sim": "Yes", "four_g": "Yes",
    "three_g": "Yes", "touch_screen": "Yes", "wifi": "Yes",
}


@st.cache_resource
def load_artifact():
    return joblib.load(ARTIFACT_PATH)


def encode_features(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Mirrors encode_features() (Section 4.4) + add_engineered_features() (Section 4.6)
    in the notebook exactly, so training-time and serving-time preprocessing never drift apart."""
    df = df.copy()
    binary_map = {"No": 0, "Yes": 1}
    for col in artifact["binary_cols"]:
        df[col] = df[col].map(binary_map)
    df[artifact["ordinal_col"]] = df[artifact["ordinal_col"]].map(
        {cat: i for i, cat in enumerate(artifact["ordinal_categories"])}
    )
    df["px_area"] = df["px_height"] * df["px_width"]
    df["sc_area"] = df["sc_h"] * df["sc_w"]
    df["ram_per_core"] = df["ram"] / df["n_cores"]
    return df[artifact["feature_cols"]]


st.set_page_config(page_title="Mobile Price Range Predictor", page_icon="\U0001F4F1", layout="centered")

st.title("\U0001F4F1 Mobile Price Range Predictor")
st.caption(
    "Predicts price_range (0=low cost → 3=very high cost) from phone specifications, "
    "using the best model selected in the assignment notebook."
)

try:
    artifact = load_artifact()
except FileNotFoundError:
    st.error(
        f"Could not find `{ARTIFACT_PATH}`. Run the notebook (Section 7) first so it saves "
        "the trained model artifact into this folder, then restart this app."
    )
    st.stop()

st.sidebar.header("Deployed model")
st.sidebar.write(f"**Model:** {artifact['model_name']}")
st.sidebar.write(f"**Features used:** {len(artifact['feature_cols'])} "
                  f"(20 raw + {len(artifact.get('engineered_cols', []))} engineered)")

if st.button("Load example phone"):
    st.session_state.update(EXAMPLE_PHONE)

bounds = artifact.get("feature_bounds", {})


def bound(col, lo_default, hi_default):
    lo, hi = bounds.get(col, (lo_default, hi_default))
    return type(lo_default)(lo), type(hi_default)(hi)


with st.form("prediction_form"):
    st.subheader("Enter phone specifications")

    col1, col2 = st.columns(2)
    with col1:
        lo, hi = bound("battery_power", 500, 2000)
        battery_power = st.number_input("Battery power (mAh)", min_value=lo, max_value=hi, step=10, key="battery_power")
        lo, hi = bound("clock_speed", 0.5, 3.0)
        clock_speed = st.number_input("Clock speed (GHz)", min_value=lo, max_value=hi, step=0.1, key="clock_speed")
        lo, hi = bound("fc", 0, 20)
        fc = st.number_input("Front camera (MP)", min_value=lo, max_value=hi, step=1, key="fc")
        lo, hi = bound("int_memory", 2, 64)
        int_memory = st.number_input("Internal memory (GB)", min_value=lo, max_value=hi, step=1, key="int_memory")
        lo, hi = bound("m_dep", 0.1, 1.0)
        m_dep = st.number_input("Mobile depth (cm)", min_value=lo, max_value=hi, step=0.1, key="m_dep")
        lo, hi = bound("n_cores", 1, 8)
        n_cores = st.number_input("Number of cores", min_value=lo, max_value=hi, step=1, key="n_cores")
        lo, hi = bound("pc", 0, 20)
        pc = st.number_input("Primary camera (MP)", min_value=lo, max_value=hi, step=1, key="pc")
        lo, hi = bound("px_height", 0, 1960)
        px_height = st.number_input("Pixel resolution height", min_value=lo, max_value=hi, step=10, key="px_height")
        lo, hi = bound("px_width", 500, 2000)
        px_width = st.number_input("Pixel resolution width", min_value=lo, max_value=hi, step=10, key="px_width")
        lo, hi = bound("ram", 256, 4000)
        ram = st.number_input("RAM (MB)", min_value=lo, max_value=hi, step=10, key="ram")
    with col2:
        lo, hi = bound("sc_h", 5, 19)
        sc_h = st.number_input("Screen height (cm)", min_value=lo, max_value=hi, step=1, key="sc_h")
        lo, hi = bound("sc_w", 0, 18)
        sc_w = st.number_input("Screen width (cm)", min_value=lo, max_value=hi, step=1, key="sc_w")
        lo, hi = bound("talk_time", 2, 20)
        talk_time = st.number_input("Talk time (hours)", min_value=lo, max_value=hi, step=1, key="talk_time")
        mobile_wt = st.selectbox("Mobile weight tier", ["Low", "Med", "High"], key="mobile_wt")
        blue = st.selectbox("Bluetooth", ["Yes", "No"], key="blue")
        dual_sim = st.selectbox("Dual SIM", ["Yes", "No"], key="dual_sim")
        four_g = st.selectbox("4G", ["Yes", "No"], key="four_g")
        three_g = st.selectbox("3G", ["Yes", "No"], key="three_g")
        touch_screen = st.selectbox("Touch screen", ["Yes", "No"], key="touch_screen")
        wifi = st.selectbox("WiFi", ["Yes", "No"], key="wifi")

    submitted = st.form_submit_button("Predict price range")

if submitted:
    raw_input = pd.DataFrame([{
        "battery_power": battery_power,
        "blue": blue,
        "clock_speed": clock_speed,
        "dual_sim": dual_sim,
        "fc": fc,
        "four_g": 1 if four_g == "Yes" else 0,
        "int_memory": int_memory,
        "m_dep": m_dep,
        "mobile_wt": mobile_wt,
        "n_cores": n_cores,
        "pc": pc,
        "px_height": px_height,
        "px_width": px_width,
        "ram": ram,
        "sc_h": sc_h,
        "sc_w": sc_w,
        "talk_time": talk_time,
        "three_g": 1 if three_g == "Yes" else 0,
        "touch_screen": touch_screen,
        "wifi": wifi,
    }])

    encoded = encode_features(raw_input, artifact)
    scaled = pd.DataFrame(artifact["scaler"].transform(encoded), columns=artifact["feature_cols"])

    model = artifact["model"]
    prediction = int(model.predict(scaled)[0])

    st.success(f"Predicted price_range: **{PRICE_RANGE_LABELS[prediction]}**")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(scaled)[0]
        proba_df = pd.DataFrame({
            "price_range": [PRICE_RANGE_LABELS[c] for c in model.classes_],
            "probability": proba,
        }).set_index("price_range")
        st.bar_chart(proba_df)
