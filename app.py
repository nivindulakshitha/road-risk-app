import json
from pathlib import Path

import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor


APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "catboost_accident_risk.cbm"
META_PATH = APP_DIR / "model_meta.json"


st.set_page_config(page_title="Road Accident Risk Predictor", page_icon="🚧", layout="centered")


@st.cache_resource
def load_model(model_path: Path) -> CatBoostRegressor:
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    return model


@st.cache_data
def load_meta(meta_path: Path) -> dict:
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


st.title("🚧 Road Accident Risk Predictor")
st.caption("Predicts accident risk (0 to 1) using a trained CatBoost regression model.")


# --- Load model + metadata ---
if not MODEL_PATH.exists():
    st.error("Model file not found: catboost_accident_risk.cbm\n\n"
             "Upload it to the same folder as app.py and redeploy.")
    st.stop()

model = load_model(MODEL_PATH)

meta = None
if META_PATH.exists():
    meta = load_meta(META_PATH)
else:
    st.warning("model_meta.json not found. The app will run with fallback inputs, "
               "but dropdown options may not perfectly match training.")


# --- Build UI from metadata ---
# Expected meta keys:
# - feature_columns: list[str]  (exact order used in training)
# - cat_cols: list[str]
# - cat_options: dict[str, list]  (unique allowed values per categorical col)
feature_columns = meta.get("feature_columns") if meta else None
cat_cols = meta.get("cat_cols") if meta else []
cat_options = meta.get("cat_options") if meta else {}

# Fallback if meta missing (edit these ONLY if you must)
fallback_cat_cols = [
    "road_type", "lighting", "weather", "time_of_day",
    "road_signs_present", "public_road", "holiday", "school_season"
]
fallback_num_cols = ["num_lanes", "curvature", "speed_limit", "num_reported_accidents"]

if not feature_columns:
    # Best-effort default order (matches what we discussed earlier)
    feature_columns = (
        ["road_type", "num_lanes", "curvature", "speed_limit", "lighting", "weather",
         "road_signs_present", "public_road", "time_of_day", "holiday", "school_season",
         "num_reported_accidents"]
    )
    cat_cols = fallback_cat_cols

# Infer numeric columns as "not categorical"
num_cols = [c for c in feature_columns if c not in set(cat_cols)]


with st.sidebar:
    st.header("ℹ️ App Info")
    st.write("**Model:** CatBoostRegressor")
    st.write("**Output:** accident_risk (0–1)")
    st.write("**Meta loaded:**", "✅ Yes" if meta else "⚠️ No")
    st.write("**Features:**", len(feature_columns))


st.subheader("Enter road conditions")

inputs = {}

# Render categorical inputs first
for c in cat_cols:
    # If options exist from metadata, use them.
    opts = cat_options.get(c)

    # Decide widget type:
    # - If boolean-like options -> selectbox for True/False
    # - Else -> selectbox with real categories
    if opts is not None and len(opts) > 0:
        # Handle boolean-ish categories
        if all(isinstance(v, (bool, int)) for v in opts) and set(opts).issubset({0, 1, True, False}):
            # normalize labels
            bool_opts = [False, True] if set(opts).issuperset({0, 1}) or set(opts).issuperset({False, True}) else opts
            val = st.selectbox(c, bool_opts, index=1 if True in bool_opts else 0)
            inputs[c] = bool(val)
        else:
            # normal categorical text
            # Streamlit needs strings for display, but we keep the original value.
            display = [str(v) for v in opts]
            chosen = st.selectbox(c, display, index=0)
            # map back to original
            inputs[c] = opts[display.index(chosen)]
    else:
        # Fallback widgets if meta missing
        if c in {"road_signs_present", "public_road", "holiday", "school_season"}:
            inputs[c] = st.checkbox(c, value=(c in {"road_signs_present", "public_road"}))
        else:
            inputs[c] = st.text_input(c, value="")  # not ideal, but keeps app running

# Render numeric inputs
st.divider()
st.markdown("**Numeric inputs**")

# Helpful defaults for numeric fields (safe)
default_map = {
    "num_lanes": 2,
    "curvature": 0.10,
    "speed_limit": 40,
    "num_reported_accidents": 1,
}

for n in num_cols:
    # Use number_input with reasonable bounds; if you know real bounds later, adjust.
    if n == "curvature":
        inputs[n] = st.number_input(n, min_value=0.0, max_value=1.0, value=float(default_map.get(n, 0.0)))
    else:
        # allow float in case the dataset uses floats
        inputs[n] = st.number_input(n, value=float(default_map.get(n, 0.0)))

# Build a single-row dataframe in EXACT training feature order
row = pd.DataFrame([{col: inputs.get(col) for col in feature_columns}])

# Best practice: coerce numeric columns to float (prevents weird types from UI)
for n in num_cols:
    row[n] = row[n].apply(safe_float)

# Predict
st.divider()
colA, colB = st.columns([1, 1])

with colA:
    predict_btn = st.button("Predict accident risk", type="primary")

with colB:
    show_inputs = st.toggle("Show model input table", value=True)

if predict_btn:
    try:
        pred = float(model.predict(row)[0])
        pred = clip01(pred)

        st.success("Prediction complete ✅")
        st.metric("Predicted accident_risk", f"{pred:.3f}")
        st.progress(pred)

        # Simple interpretation text
        if pred < 0.33:
            st.info("Interpretation: Lower risk (relative to this dataset).")
        elif pred < 0.66:
            st.warning("Interpretation: Moderate risk (relative to this dataset).")
        else:
            st.error("Interpretation: Higher risk (relative to this dataset).")

        if show_inputs:
            st.subheader("Model input (1 row)")
            st.dataframe(row)

    except Exception as e:
        st.error("Prediction failed. Common reasons:\n"
                 "- Category mismatch (fix by using model_meta.json)\n"
                 "- Missing/incorrect model file\n\n"
                 f"Error: {e}")
