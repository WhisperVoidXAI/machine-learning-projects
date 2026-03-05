import streamlit as st
import pandas as pd
import numpy as np
import joblib
from openai import OpenAI

# ==============================
# CONFIG
# ==============================
st.set_page_config(
    page_title="AI Real Estate Intelligence",
    layout="wide",
)

# ==============================
# LOAD MODELS (NO TRAINING HERE)
# ==============================
@st.cache_resource
def load_models():
    lower = joblib.load(r"D:\Desktop\ME_BIG\model_lower.pkl")
    median = joblib.load(r"D:\Desktop\ME_BIG\model_median.pkl")
    upper = joblib.load(r"D:\Desktop\ME_BIG\model_upper.pkl")
    return lower, median, upper

model_lower, model_median, model_upper = load_models()

# ==============================
# HELPER FUNCTIONS
# ==============================
def calculate_risk(lower, upper, median):
    if median == 0:
        return 0
    return (upper - lower) / median


def risk_label(score):
    if score < 0.1:
        return "Low Risk"
    elif score < 0.2:
        return "Moderate Risk"
    else:
        return "High Risk"


def lead_score(budget, roi):
    if budget > 150000 and roi > 0.15:
        return "High Intent"
    elif roi > 0.08:
        return "Medium Intent"
    else:
        return "Low Intent"


def monte_carlo_simulation(base_price, growth_rate, years=3, simulations=1000):
    returns = np.random.normal(growth_rate, 0.03, simulations)
    future_prices = base_price * (1 + returns) ** years
    return future_prices


# ==============================
# UI HEADER
# ==============================
st.title("🏢 AI-Powered Real Estate Intelligence Platform")
st.markdown("---")

tab1, tab2, tab3 = st.tabs([
    "📊 Property Valuation",
    "📈 Investment Analysis",
    "🤖 AI Sales Agent"
])

# =====================================================
# TAB 1 — PROPERTY VALUATION
# =====================================================
with tab1:

    st.header("Smart Property Price Prediction")

    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area (m²)", 50, 500)
        bedrooms = st.number_input("Bedrooms", 1, 6)
        bathrooms = st.number_input("Bathrooms", 1, 5)
        year_built = st.number_input("Year Built", 1990, 2024)

    with col2:
        location = st.selectbox(
            "Location",
            ["Abdoun", "Dabouq", "Khalda", "Jubaiha", "Tabarbour"]
        )
        distance = st.slider("Distance to Center (km)", 1.0, 20.0)
        has_parking = st.checkbox("Parking")
        has_elevator = st.checkbox("Elevator")
        property_type = st.selectbox("Property Type", ["apartment", "villa"])

    if st.button("Predict Property Value"):

        input_df = pd.DataFrame([{
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "location": location,
            "property_type": property_type,
            "year_built": year_built,
            "distance_to_center": distance,
            "has_parking": int(has_parking),
            "has_elevator": int(has_elevator)
        }])

        lower = model_lower.predict(input_df)[0]
        median = model_median.predict(input_df)[0]
        upper = model_upper.predict(input_df)[0]

        risk_score_value = calculate_risk(lower, upper, median)
        risk = risk_label(risk_score_value)

        st.metric("Estimated Market Value", f"{median:,.0f} JOD")
        st.write(f"Confidence Interval (80%): {lower:,.0f} - {upper:,.0f} JOD")

        if risk == "Low Risk":
            st.success(risk)
        elif risk == "Moderate Risk":
            st.warning(risk)
        else:
            st.error(risk)

# =====================================================
# TAB 2 — INVESTMENT ANALYSIS
# =====================================================
with tab2:

    st.header("AI Investment Intelligence")

    purchase_price = st.number_input("Purchase Price (JOD)", 10000, 1000000)
    years = st.slider("Investment Duration (Years)", 1, 10, 3)
    annual_growth = st.slider("Expected Annual Growth %", 1, 15, 5)

    if st.button("Run Investment Analysis"):

        growth = annual_growth / 100
        expected_price = purchase_price * ((1 + growth) ** years)
        roi = (expected_price - purchase_price) / purchase_price

        st.metric("Expected Future Price", f"{expected_price:,.0f} JOD")
        st.metric("Projected ROI", f"{roi*100:.2f}%")

        # Monte Carlo Simulation
        simulation = monte_carlo_simulation(
            purchase_price,
            growth,
            years=years
        )

        st.subheader("Monte Carlo Simulation")
        st.line_chart(simulation)

        intent = lead_score(purchase_price, roi)
        st.info(f"Client Investment Intent: {intent}")

# =====================================================
# TAB 3 — AI SALES AGENT
# =====================================================
with tab3:

    st.header("AI Real Estate Sales Agent")

    api_key = st.text_input("Enter OpenAI API Key", type="password")
    user_question = st.text_area("Ask about properties, risk, or investment strategy")

    if api_key and user_question:

        client = OpenAI(api_key=api_key)

        prompt = f"""
        You are a professional AI real estate advisor in Jordan.
        Provide:
        1. Clear recommendation
        2. Risk evaluation
        3. Client intent classification (High / Medium / Low)
        4. Persuasive closing strategy

        Question:
        {user_question}
        """

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )

        st.write(response.choices[0].message.content)