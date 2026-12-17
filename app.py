"""Agri Predictive Analytics | Streamlit dashboard.

Reports are from synthetic data. Live predictions require the original trained
model and preprocessor artifacts; metrics are never presented as forecasts.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

st.set_page_config(page_title="Agri Predictive Analytics", page_icon="🌾", layout="wide")
st.title("🌾 Agri Predictive Analytics")
st.caption("Vidarbha crop yield • Six districts • Five crops • Historical evaluation 2015–2024")
st.info("Educational portfolio project using **synthetic agricultural data**. Not verified real-world farm forecasts.")

@st.cache_data
def get_csv(filename):
    path = REPORTS / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

@st.cache_data
def get_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

@st.cache_resource
def get_models():
    import joblib
    return (
        joblib.load(MODELS / "tuned_lightgbm_model.joblib"),
        joblib.load(MODELS / "preprocessor.joblib"),
    )

metrics = get_json(REPORTS / "final_test_metrics.json")
districts = get_csv("district_test_performance.csv")
crops = get_csv("crop_test_performance.csv")
comparison = get_csv("model_comparison.csv")
cv = get_csv("chronological_cv_summary.csv")
section = st.sidebar.radio("Navigation", ["Overview", "District insights", "Crop insights", "Model comparison", "Predict yield", "About"])
st.sidebar.markdown("[Source repository](https://github.com/Yash-0330/AGRI-PREDICTIVE-ANALYTICS)")
st.sidebar.caption("Train: 2015–2022 | Validation: 2023 | Test: 2024")

if section == "Overview":
    st.subheader("2024 held-out test performance")
    if metrics:
        a, b, c, d = st.columns(4)
        a.metric("Test records", f"{metrics['Test_Records']:,}")
        b.metric("MAE (q/ha)", f"{metrics['MAE_q_per_ha']:.3f}")
        c.metric("RMSE (q/ha)", f"{metrics['RMSE_q_per_ha']:.3f}")
        d.metric("R²", f"{metrics['R2']:.3f}")
        x, y = st.columns(2)
        x.metric("Mean actual yield (q/ha)", f"{metrics['Mean_Actual_Yield']:.2f}")
        y.metric("Mean predicted yield (q/ha)", f"{metrics['Mean_Predicted_Yield']:.2f}")
    else:
        st.warning("Final test metrics report is missing.")
    if not crops.empty:
        st.subheader("Actual vs predicted yield by crop")
        st.bar_chart(crops.set_index("crop")[["Mean_Actual_Yield", "Mean_Predicted_Yield"]])
    if not districts.empty:
        st.subheader("District prediction error (MAE, q/ha)")
        st.bar_chart(districts.set_index("district")["MAE"])

elif section in ("District insights", "Crop insights"):
    is_district = section == "District insights"
    df = districts if is_district else crops
    key = "district" if is_district else "crop"
    st.subheader(f"{section} — 2024 test set")
    if df.empty:
        st.warning("Required evaluation CSV was not found.")
    else:
        values = df[key].dropna().tolist()
        selected = st.multiselect(f"Select {key}s", values, default=values)
        shown = df[df[key].isin(selected)]
        if shown.empty:
            st.info("Select at least one value.")
        else:
            st.bar_chart(shown.set_index(key)[["Mean_Actual_Yield", "Mean_Predicted_Yield"]])
            st.bar_chart(shown.set_index(key)["MAE"])
            st.dataframe(shown, hide_index=True, use_container_width=True)
            st.download_button("Download selected results", shown.to_csv(index=False), f"{key}_summary.csv", "text/csv")

elif section == "Model comparison":
    st.subheader("2023 validation: model benchmark")
    if comparison.empty:
        st.warning("Model comparison CSV was not found.")
    else:
        st.bar_chart(comparison.set_index("Model")[["MAE", "RMSE"]])
        st.dataframe(comparison.sort_values("MAE"), hide_index=True, use_container_width=True)
    st.subheader("Chronological cross-validation")
    if not cv.empty:
        st.dataframe(cv.sort_values("Mean_MAE"), hide_index=True, use_container_width=True)
    selection = get_json(MODELS / "tuned_lightgbm_selection.json")
    if selection:
        st.caption(f"Selected: {selection.get('selected_configuration')} — {selection.get('selection_method')}")

elif section == "Predict yield":
    st.subheader("Predict crop yield (optional trained model)")
    required = [MODELS / "tuned_lightgbm_model.joblib", MODELS / "preprocessor.joblib"]
    if not all(p.exists() for p in required):
        st.warning("Prediction is disabled until both `models/tuned_lightgbm_model.joblib` and `models/preprocessor.joblib` are deployed. The evaluation dashboard works without them.")
        st.code("python src/preprocessing_pipeline.py\npython src/chronological_cv_tuning.py", language="bash")
    else:
        try:
            model, preprocessor = get_models()
            with st.form("predict_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    district = st.selectbox("District", ["Akola", "Amravati", "Chandrapur", "Nagpur", "Wardha", "Yavatmal"])
                    taluka = st.text_input("Taluka (from training dataset)")
                    crop = st.selectbox("Crop", ["Cotton", "Gram", "Soybean", "Tur", "Wheat"])
                    season = st.selectbox("Season", ["Kharif", "Rabi"])
                    year = st.number_input("Year", min_value=2015, max_value=2035, value=2024)
                    area = st.number_input("Area (hectares)", min_value=0.01, value=2.0)
                with c2:
                    lpa = st.number_input("Long-period rainfall average (mm)", min_value=1.0, value=900.0)
                    rain = st.number_input("Rainfall up to forecast cutoff (mm)", min_value=0.0, value=600.0)
                    dry = st.number_input("Maximum dry spell (days)", min_value=0, value=10)
                    heavy = st.number_input("Heavy rain days", min_value=0, value=4)
                    nitrogen = st.number_input("Soil nitrogen", min_value=0.0, value=250.0)
                    phosphorus = st.number_input("Soil phosphorus", min_value=0.0, value=35.0)
                    potassium = st.number_input("Soil potassium", min_value=0.0, value=190.0)
                with c3:
                    carbon = st.number_input("Soil organic carbon", min_value=0.0, value=0.6)
                    ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
                    msp = st.number_input("MSP (INR/quintal)", min_value=0.0, value=4500.0)
                    prev_yield = st.number_input("Previous-year district-crop yield (q/ha)", min_value=0.0, value=13.0)
                    rolling = st.number_input("Historical 3-year rolling yield (q/ha)", min_value=0.0, value=13.0)
                    prev_rain = st.number_input("Previous-year district rainfall (mm)", min_value=0.0, value=600.0)
                submitted = st.form_submit_button("Predict", type="primary")
            if submitted:
                if not taluka.strip():
                    st.error("Enter a taluka represented in the original training dataset.")
                else:
                    # Match src/feature_engineering.py formulas exactly.
                    features = {
                        "year":year,"area_hectares":area,"lpa_rainfall_mm":lpa,
                        "cum_rainfall_cutoff_mm":rain,"dry_spell_max_days":dry,
                        "heavy_rain_days":heavy,"soil_nitrogen":nitrogen,
                        "soil_phosphorus":phosphorus,"soil_potassium":potassium,
                        "soil_organic_carbon":carbon,"soil_ph":ph,"msp_quintal":msp,
                        "rainfall_was_missing":0,"rainfall_adequacy_ratio":rain/lpa,
                        "rainfall_difference_mm":rain-lpa,
                        "rainfall_per_dry_spell_day":rain/(dry+1),
                        "weather_stress_index":dry*0.6+heavy*0.4,
                        "total_npk":nitrogen+phosphorus+potassium,
                        "nitrogen_phosphorus_ratio":nitrogen/(phosphorus+1),
                        "potassium_nitrogen_ratio":potassium/(nitrogen+1),
                        "soil_ph_distance_from_6_5":abs(ph-6.5),
                        "log_area_hectares":np.log1p(area),
                        "years_since_2015":year-2015,
                        "previous_year_yield_q_per_ha":prev_yield,
                        "rolling_3_year_yield_q_per_ha":rolling,
                        "previous_year_rainfall_mm":prev_rain,
                        "district":district,"taluka":taluka.strip(),
                        "crop":crop,"season":season
                    }
                    try:
                        names = list(preprocessor.feature_names_in_)
                        missing = sorted(set(names)-set(features))
                        if missing:
                            st.error(f"Model expects unavailable inputs: {missing}")
                        else:
                            input_df = pd.DataFrame([features])[names]
                            prediction = max(0, float(model.predict(preprocessor.transform(input_df))[0]))
                            st.metric("Estimated yield", f"{prediction:.2f} q/ha")
                            st.caption("Demo estimate on synthetic-data distribution, not a validated crop forecast.")
                            if year > 2024:
                                st.warning("Future years are outside the 2015–2024 evaluation range.")
                    except Exception as exc:
                        st.error(f"Prediction could not be computed: {exc}")
        except Exception as exc:
            st.error(f"Trained model files could not be loaded: {exc}")

else:
    st.subheader("Project methodology")
    st.markdown("""
    - **Study area:** Akola, Amravati, Chandrapur, Nagpur, Wardha, Yavatmal.
    - **Crops:** Cotton, Gram, Soybean, Tur and Wheat.
    - **Training period:** 2015–2022; **validation:** 2023; **held-out test:** 2024.
    - **Approaches:** Baseline, Ridge, Random Forest and LightGBM; chronological CV.
    - **Target:** Crop yield in quintals per hectare.
    - **Important:** Dataset is synthetic and not a substitute for field-validated agricultural data.
    """)
    st.markdown("[Read the full project README](https://github.com/Yash-0330/AGRI-PREDICTIVE-ANALYTICS)")
