# app_batch.py
# Batch calculator for MARS (Metabolically Anthropometric Risk Score)

import numpy as np
import pandas as pd
import streamlit as st
from joblib import load
from io import BytesIO
import os

# ================================================================
# 0) Page config
# ================================================================
st.set_page_config(
    page_title="MARS – Batch Calculator",
    page_icon="📊",
    layout="centered"
)

st.title("📊 MARS – Batch Risk Score (Excel Upload)")
st.markdown(
    """
    Upload an Excel file with anthropometric data for multiple participants.  
    The app will calculate the **MARS score (0–100)** and a **risk category** for each row.  
    """
)

# ================================================================
# 1) Load trained pipeline
# ================================================================
MODEL_PATH = "MARS_elasticnet_pipeline.joblib"

@st.cache_resource
def load_model(path: str):
    if not os.path.exists(path):
        st.error(f"❌ Model file not found: `{path}`")
        st.stop()
    return load(path)

mars_pipe = load_model(MODEL_PATH)


# ================================================================
# 2) Coding: sex & race/ethnicity  (must match TRAIN model)
# ================================================================
# NHANES RIDRETH3 mapping (the same one you used in basemodels)
RACE_MAP = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other / Multi-racial",
}

# Reverse map: label -> code
RACE_LABEL_TO_CODE = {v: k for k, v in RACE_MAP.items()}

def map_sex(series: pd.Series) -> pd.Series:
    """Map sex to NHANES codes: 1 = male, 2 = female."""
    def _one(x):
        if pd.isna(x):
            return np.nan
        s = str(x).strip().lower()
        if s in ["1", "male", "m"]:
            return 1
        if s in ["2", "female", "f"]:
            return 2
        return np.nan
    return series.apply(_one)

def map_race_ethnicity(series: pd.Series) -> pd.Series:
    """
    Map human-friendly race/ethnicity labels OR NHANES codes
    to RIDRETH3 numeric codes.
    Accepts either integers (1,2,3,4,6,7) or labels from RACE_MAP.
    """
    def _one(x):
        if pd.isna(x):
            return np.nan
        # already numeric code
        if isinstance(x, (int, float)) and int(x) in RACE_MAP:
            return int(x)
        # label string
        s = str(x).strip()
        if s in RACE_LABEL_TO_CODE:
            return RACE_LABEL_TO_CODE[s]
        return np.nan
    return series.apply(_one)


# ================================================================
# 3) Risk thresholds (fixed from TRAIN percentiles)
#    20th, 40th, 60th, 80th percentiles on EN_score_0_100 (TRAIN)
# ================================================================
RISK_THRESHOLDS = {
    "very_low": 26.86,
    "low":      42.98,
    "moderate": 57.32,
    "high":     72.31,
}

def categorize_risk(score_0_100: float) -> str:
    """Return categorical risk label from 0–100 MARS score."""
    s = score_0_100
    if s <= RISK_THRESHOLDS["very_low"]:
        return "Very Low"
    elif s <= RISK_THRESHOLDS["low"]:
        return "Low"
    elif s <= RISK_THRESHOLDS["moderate"]:
        return "Moderate"
    elif s <= RISK_THRESHOLDS["high"]:
        return "High"
    else:
        return "Very High"


# ================================================================
# 4) Excel template generator (no external engines)
# ================================================================
def create_template_excel() -> BytesIO:
    """
    Create an in-memory Excel template with user-friendly column names
    and small codebook sheets for Sex and Race/Ethnicity.
    """
    cols = [
        "Participant_ID",
        "Age_years",
        "Sex",              # 1 = Male, 2 = Female (or use text)
        "Race_Ethnicity",   # code 1,2,3,4,6,7 or text label
        "Weight_kg",
        "Height_cm",
        "Waist_cm",
        "LegLength_cm",
        "ArmCircumference_cm",
        "ArmLength_cm",
    ]

    # Empty template (only headers)
    df_template = pd.DataFrame(columns=cols)

    # Codebook for Sex
    df_sex = pd.DataFrame(
        {
            "Sex_Label": ["Male", "Female"],
            "Sex_Code": [1, 2],
        }
    )

    # Codebook for Race/Ethnicity
    df_race = pd.DataFrame(
        {
            "RaceEth_Code": list(RACE_MAP.keys()),
            "RaceEth_Label": list(RACE_MAP.values()),
        }
    )

    output = BytesIO()
    # NO explicit engine -> pandas uses openpyxl for .xlsx
    with pd.ExcelWriter(output) as writer:
        df_template.to_excel(writer, index=False, sheet_name="MARS_input")
        df_sex.to_excel(writer, index=False, sheet_name="Codebook_Sex")
        df_race.to_excel(writer, index=False, sheet_name="Codebook_Race")

    output.seek(0)
    return output


# ================================================================
# 5) Sidebar: download template
# ================================================================
st.sidebar.header("Template")
st.sidebar.markdown(
    "Download an Excel template, fill it with your data, then upload it below."
)

template_bytes = create_template_excel()
st.sidebar.download_button(
    label="📥 Download Excel template",
    data=template_bytes,
    file_name="MARS_batch_template.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)


# ================================================================
# 6) File upload
# ================================================================
st.header("1️⃣ Upload Excel file")

uploaded = st.file_uploader(
    "Upload a completed template (.xlsx)",
    type=["xlsx"],
)

required_cols = [
    "Participant_ID",
    "Age_years",
    "Sex",
    "Race_Ethnicity",
    "Weight_kg",
    "Height_cm",
    "Waist_cm",
    "LegLength_cm",
    "ArmCircumference_cm",
    "ArmLength_cm",
]

if uploaded is not None:
    try:
        df_in = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"❌ Error reading Excel file: {e}")
        st.stop()

    st.subheader("Preview of uploaded file")
    st.dataframe(df_in.head())

    # Check required columns
    missing = [c for c in required_cols if c not in df_in.columns]
    if missing:
        st.error(f"❌ Missing required columns: {missing}")
        st.stop()

    st.header("2️⃣ Calculate MARS scores")

    if st.button("Calculate MARS for all rows"):
        df = df_in.copy()

        # --- Map sex & race to numeric codes
        df["Sex_code"] = map_sex(df["Sex"])
        df["Race_code"] = map_race_ethnicity(df["Race_Ethnicity"])

        # Quick sanity check
        if df["Sex_code"].isna().any():
            st.warning("⚠ Some Sex values could not be mapped (will be dropped).")
        if df["Race_code"].isna().any():
            st.warning("⚠ Some Race_Ethnicity values could not be mapped (will be dropped).")

        # Drop rows with missing essential predictors
        model_cols = [
            "Age_years",
            "Sex_code",
            "Race_code",
            "Weight_kg",
            "Height_cm",
            "Waist_cm",
            "LegLength_cm",
            "ArmCircumference_cm",
            "ArmLength_cm",
        ]
        df_model = df[model_cols].copy()
        mask_valid = df_model.notna().all(axis=1)
        n_before = len(df_model)
        df_model = df_model[mask_valid]
        df_valid = df.loc[mask_valid].copy()
        n_after = len(df_model)

        if n_after == 0:
            st.error("❌ No complete rows available for prediction.")
            st.stop()

        if n_after < n_before:
            st.info(f"ℹ {n_before - n_after} rows had missing data and were excluded.")

        # Build matrix in the exact order of training features
        X = np.column_stack(
            [
                df_model["Age_years"].values,          # RIDAGEYR
                df_model["Sex_code"].values,          # RIAGENDR
                df_model["Race_code"].values,         # RIDRETH3
                df_model["Weight_kg"].values,         # BMXWT
                df_model["Height_cm"].values,         # BMXHT
                df_model["Waist_cm"].values,          # BMXWAIST
                df_model["LegLength_cm"].values,      # BMXLEG
                df_model["ArmCircumference_cm"].values,  # BMXARMC
                df_model["ArmLength_cm"].values,      # BMXARML
            ]
        )

        # --- Predict MU probability with MARS pipeline
        prob_mu = mars_pipe.predict_proba(X)[:, 1]
        mars_score = prob_mu * 100.0

        # --- Categorize risk
        risk_labels = [categorize_risk(s) for s in mars_score]

        # --- Build output dataframe
        df_out = df_valid.copy()
        df_out["MARS_score_0_100"] = mars_score.round(1)
        df_out["MARS_risk"] = risk_labels

        st.success(f"✅ Calculated MARS for {len(df_out)} participants.")

        st.subheader("Preview of results")
        st.dataframe(df_out.head())

        # --- Save to in-memory Excel for download
        out_bytes = BytesIO()
        with pd.ExcelWriter(out_bytes) as writer:
            df_out.to_excel(writer, index=False, sheet_name="MARS_results")
        out_bytes.seek(0)

        st.download_button(
            label="📤 Download results as Excel",
            data=out_bytes,
            file_name="MARS_batch_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

else:
    st.info("⬆ Please upload an Excel file using the template.")
