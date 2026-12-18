"""Streamlit dashboard: property valuation, investment analysis and an optional AI advisor.

    streamlit run app.py

The AI advisor tab uses the OpenAI API: set OPENAI_API_KEY in the environment (or a .env file),
or paste a key in the sidebar. The key is never stored.
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from valuation import LOCATIONS, PROPERTY_TYPES, Valuator, investment_projection

st.set_page_config(page_title="Real Estate Price Intelligence", page_icon="🏢", layout="wide")


@st.cache_resource
def get_valuator() -> Valuator | None:
    try:
        return Valuator.load()
    except FileNotFoundError:
        return None


def ask_advisor(api_key: str, question: str, context: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.3,
        messages=[
            {"role": "system", "content": (
                "You are a professional real-estate advisor for Amman, Jordan. Answer concisely in the user's "
                "language. Give: 1) a clear recommendation, 2) the main risks, 3) the client's intent "
                "(High / Medium / Low). Base figures only on the context provided; say when data is missing.")},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"},
        ],
    )  # fmt: skip
    return response.choices[0].message.content


st.title("🏢 Real Estate Price Intelligence — Amman")
valuator = get_valuator()
if valuator is None:
    st.error("No trained model found. Run `python train.py` in this folder, then reload the page.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API key (AI advisor tab)", type="password",
                            value=os.getenv("OPENAI_API_KEY", ""))  # fmt: skip
    st.caption("Prices are in Jordanian dinars (JOD). The model is trained on a synthetic dataset.")

tab_value, tab_invest, tab_ai = st.tabs(["📊 Valuation", "📈 Investment", "🤖 AI advisor"])

with tab_value:
    c1, c2, c3 = st.columns(3)
    area = c1.number_input("Area (m²)", 40, 1000, 180, step=10)
    bedrooms = c1.number_input("Bedrooms", 1, 8, 3)
    bathrooms = c1.number_input("Bathrooms", 1, 6, 2)
    location = c2.selectbox("Neighbourhood", LOCATIONS, index=2)
    property_type = c2.selectbox("Property type", PROPERTY_TYPES)
    year_built = c2.number_input("Year built", 1990, 2026, 2015)
    distance = c3.slider("Distance to centre (km)", 1.0, 20.0, 6.0)
    has_parking = c3.checkbox("Parking", True)
    has_elevator = c3.checkbox("Elevator", True)

    v = valuator.predict_one(area=area, bedrooms=bedrooms, bathrooms=bathrooms, location=location,
                             property_type=property_type, year_built=year_built, distance_to_center=distance,
                             has_parking=int(has_parking), has_elevator=int(has_elevator))  # fmt: skip
    st.session_state["valuation"] = v
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated value", f"{v.price:,.0f} JOD")
    m2.metric("80% interval", f"{v.lower:,.0f} – {v.upper:,.0f}")
    m3.metric("Valuation risk", v.risk, f"interval ±{v.interval_width_pct / 2:.0f}%", delta_color="off")

with tab_invest:
    default_price = int(st.session_state.get("valuation").price) if "valuation" in st.session_state else 150_000
    c1, c2, c3 = st.columns(3)
    price = c1.number_input("Purchase price (JOD)", 10_000, 5_000_000, default_price, step=5_000)
    years = c2.slider("Holding period (years)", 1, 15, 5)
    growth = c3.slider("Expected yearly growth (%)", -5.0, 15.0, 5.0, 0.5)
    result = investment_projection(price, years, growth / 100)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected value", f"{result['expected_price']:,.0f} JOD")
    m2.metric("Expected ROI", f"{result['roi_pct']:.1f}%")
    m3.metric("10–90% range", f"{result['p10_price'] / 1000:,.0f}k – {result['p90_price'] / 1000:,.0f}k")
    m4.metric("Chance of loss", f"{result['probability_of_loss_pct']:.1f}%")
    st.info(f"Recommendation: **{result['recommendation']}**")
    hist = pd.cut(pd.Series(result["simulated_prices"]), 30).value_counts(sort=False)
    st.bar_chart(pd.Series(hist.values, index=[f"{i.mid / 1000:,.0f}k" for i in hist.index]),
                 x_label="Simulated value (JOD)", y_label="Simulations")  # fmt: skip

with tab_ai:
    question = st.text_area("Ask about a property, a neighbourhood or an investment strategy")
    if st.button("Ask the advisor", disabled=not question):
        if not api_key:
            st.warning("Add an OpenAI API key in the sidebar (or set OPENAI_API_KEY).")
        else:
            val = st.session_state.get("valuation")
            context = (
                (
                    f"Current valuation: {val.price:,.0f} JOD (80% interval {val.lower:,.0f}–{val.upper:,.0f}, "
                    f"risk {val.risk}). Neighbourhoods by price: {', '.join(LOCATIONS)}."
                )
                if val
                else "None"
            )
            with st.spinner("Thinking…"):
                try:
                    st.markdown(ask_advisor(api_key, question, context))
                except Exception as exc:  # network / auth errors are shown, not raised
                    st.error(f"The AI advisor is unavailable: {exc}")
