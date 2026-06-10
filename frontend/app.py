import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import io

# 1. Page Configuration
st.set_page_config(page_title="AI Credit Risk Analyst", page_icon="🏦", layout="wide")

with st.sidebar:
    # In recent Streamlit versions, you can add a logo at the top left
    st.image("frontend/my_logo.jpg", width=250)

# 2. Load Assets (Cached so it doesn't reload on every button click)
@st.cache_resource
def load_models():
    # Find exactly where this app.py file lives
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Go up one level to the root folder, then into outputs/
    outputs_dir = os.path.join(current_dir, "..", "outputs")
    
    # Load the files using the absolute path
    model = joblib.load(os.path.join(outputs_dir, "best_model.pkl"))
    scaler = joblib.load(os.path.join(outputs_dir, "scaler.pkl"))
    model_columns = joblib.load(os.path.join(outputs_dir, "model_columns.pkl"))
    
    return model, scaler, model_columns

try:
    model, scaler, model_columns = load_models()
except Exception as e:
    st.error(f"Failed to load model artifacts. Ensure 'outputs/' folder exists and models are saved. Error: {e}")
    st.stop()

# 3. Translation Dictionary
feature_translations = {
    "debt_ratio": "elevated debt levels relative to financial capacity",
    "years_in_operation": "a short operating history",
    "ebitda_margin": "razor-thin operating profitability",
    "revenue_growth": "declining year-over-year revenue",
    "interest_coverage": "a weak ability to service existing interest expenses",
    "cash_ratio": "low short-term liquidity",
    "revenue_m": "lower overall annual revenue",
    "employee_count": "lower employee headcount",
    "debt_to_margin": "high debt burden relative to profit margins",
    "flag_weak_liquidity": "explicit qualitative flags regarding weak liquidity",
    "flag_declining_revenue": "analyst notes indicating declining revenue",
    "text_pca_4": "qualitative risk signals found in the business narrative"
}

EXPECTED_COLUMNS = [
    "company_id", "company_name", "sector", "country", "revenue_m", 
    "ebitda_margin", "debt_ratio", "interest_coverage", "cash_ratio", 
    "years_in_operation", "employee_count", "revenue_growth", "business_description",
    "revenue_per_employee", "revenue_to_age", "debt_to_margin", "net_text_risk_score",
    "text_pca_1", "text_pca_2", "text_pca_3", "text_pca_4", "text_pca_5", "text_distress_probability"
]

# 4. Sidebar Configuration
with st.sidebar:
    st.title("🏦 Fasanara AI Analyst")
    st.markdown("---")
    st.markdown("""
    **How to use:**
    1. Open your **pre-processed** `test_data.csv`.
    2. Copy the **header row** AND a **single company's data row**.
    3. Paste them into the input box.
    4. The AI will immediately output the 4 required assessment fields.
    """)
    st.info("This tool evaluates structured financials alongside NLP-extracted narrative features.")

# 5. Main UI
st.title("AI-Assisted Credit Risk Screener")
st.markdown("Enter raw company data below to generate an instant risk assessment and AI analyst explanation.")

# Input Box
raw_csv_input = st.text_area(
    "Paste Company Data Row Here (No Header Needed)", 
    height=100, 
    placeholder="C-10023,TechCorp,IT,US,25.5,0.15,0.85,1.2,0.4,5,150,-0.05,The company provides..."
)

if st.button("Generate Risk Assessment", type="primary"):
    if raw_csv_input:
        try:
            # 6. Parse Input Data (Apply hardcoded columns)
            input_df = pd.read_csv(io.StringIO(raw_csv_input), header=None, names=EXPECTED_COLUMNS)
            
            # Smart Check: If the user accidentally pasted the header row, drop it
            if input_df.iloc[0]["company_id"] == "company_id":
                input_df = input_df.iloc[1:].reset_index(drop=True)
            
            if len(input_df) == 0:
                st.error("Please paste a valid row of company data.")
            else:
                target_company = input_df.iloc[[0]].copy()
                company_id = target_company["company_id"].values[0]
                
                # 7. Preprocess Data
                X_test = target_company.drop(columns=["company_id", "company_name", "business_description"], errors="ignore")
                X_test = pd.get_dummies(X_test, drop_first=True)
                
                # Align with training columns & scale
                X_test = X_test.reindex(columns=model_columns, fill_value=0)
                X_test_scaled = scaler.transform(X_test)

                # 8. Predict Risk
                probability = model.predict_proba(X_test_scaled)[0, 1]
                
                if probability >= 0.50:
                    risk_rating = "High"
                    status_color = "red"
                elif probability >= 0.35:
                    risk_rating = "Medium"
                    status_color = "orange"
                else:
                    risk_rating = "Low"
                    status_color = "green"

                # 9. Generate AI Explanation
                coefficients = model.coef_[0]
                company_contributions = X_test_scaled[0] * coefficients
                
                contrib_df = pd.DataFrame({
                    "Feature": model_columns,
                    "Contribution": company_contributions
                })

                top_risks = contrib_df.sort_values(by="Contribution", ascending=False).head(2)
                raw_driver_1 = top_risks.iloc[0]["Feature"]
                raw_driver_2 = top_risks.iloc[1]["Feature"]
                
                driver_1 = feature_translations.get(raw_driver_1, raw_driver_1.replace("_", " "))
                driver_2 = feature_translations.get(raw_driver_2, raw_driver_2.replace("_", " "))
                
                if risk_rating in ["High", "Medium"]:
                    explanation = f"Flagged as {risk_rating} Risk. This assessment is primarily driven by {driver_1}, compounded by {driver_2}."
                else:
                    explanation = f"Assessed as Low Risk. While there was minor upward pressure from {driver_1}, it was fully offset by strong protective financial factors."

                # 10. Display Results Cleanly
                st.markdown("---")
                st.subheader(f"Fasanara Deliverable Output for: `{company_id}`")
                
                # Create a layout that highlights the 4 exact requirements
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric(label="Predicted Default Probability", value=f"{probability:.4f}")
                with col2:
                    st.markdown(f"### Risk Rating: :{status_color}[{risk_rating}]")
                    
                st.markdown("### 📝 Analyst Explanation")
                st.info(explanation)
                
        except Exception as e:
            st.error(f"Error processing data. Please ensure the pasted text matches the expected CSV format. \n\nDetails: {str(e)}")