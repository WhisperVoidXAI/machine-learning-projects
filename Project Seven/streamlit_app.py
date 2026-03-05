import streamlit as st
import pandas as pd
import numpy as np
import joblib
from openai import OpenAI

st.set_page_config(layout="wide")

# تحميل النموذج
model = joblib.load(r"D:\Desktop\ME_BIG\xgb_model_pipeline.pkl")

st.title("AI-Powered Real Estate Intelligence Platform")

tab1, tab2, tab3 = st.tabs([
    "Property Valuation",
    "Investment Analysis",
    "AI Sales Agent"
])

with tab1:
    st.header("Property Price Prediction")

    area = st.number_input("Area (m²)", 50, 500)
    bedrooms = st.number_input("Bedrooms", 1, 6)
    bathrooms = st.number_input("Bathrooms", 1, 5)
    location = st.selectbox("Location", 
        ["Abdoun","Dabouq","Khalda","Jubaiha","Tabarbour"])
    year_built = st.number_input("Year Built", 1990, 2024)
    distance = st.slider("Distance to Center (km)", 1.0, 20.0)
    has_parking = st.checkbox("Parking")
    has_elevator = st.checkbox("Elevator")
    property_type = st.selectbox("Property Type", 
        ["apartment","villa"])

    if st.button("Predict Price"):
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

        prediction = model.predict(input_df)[0]

        st.success(f"Estimated Price: {prediction:,.0f} JOD")


with tab2:
    st.header("Investment Analysis")

    purchase_price = st.number_input("Purchase Price (JOD)", 10000, 1000000)
    years = st.slider("Investment Duration (Years)", 1, 10, 3)
    annual_growth = st.slider("Expected Annual Growth %", 1, 15, 5)

    if st.button("Analyze Investment"):

        growth = annual_growth / 100
        expected_price = purchase_price * ((1 + growth) ** years)
        roi = (expected_price - purchase_price) / purchase_price

        if roi > 0.2:
            recommendation = "Strong Buy"
        elif roi > 0.1:
            recommendation = "Moderate Opportunity"
        else:
            recommendation = "Low Return"

        st.write(f"Expected Future Price: {expected_price:,.0f} JOD")
        st.write(f"ROI: {roi*100:.2f}%")
        st.info(f"Recommendation: {recommendation}")
with tab3:
    st.header("AI Sales Agent")

    api_key = st.text_input("Enter OpenAI API Key", type="password")
    user_question = st.text_input("Ask about properties or investment")

    if api_key and user_question:
        client = OpenAI(api_key=api_key)

        prompt = f"""
                You are a professional real estate sales AI agent in Jordan.
                Answer concisely and professionally.
                Also classify client intent: High, Medium, Low.
                Question: {user_question}
                """

        response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role":"user","content":prompt}],
                    temperature=0.3
                )

        st.write(response.choices[0].message.content)