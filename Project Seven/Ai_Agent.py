import streamlit as st
from openai import OpenAI

client = OpenAI(api_key="YOUR_API_KEY")

# جمع بيانات العميل
st.title("HAS AI Sales Agent")
with st.form("client_form"):
    name = st.text_input("Name")
    email = st.text_input("Email")
    budget = st.number_input("Budget (JOD)")
    preferred_location = st.selectbox("Preferred Location", ["Abdoun","Dabouq","Khalda","Jubaiha","Tabarbour"])
    submitted = st.form_submit_button("Submit")
    
    if submitted:
        st.write(f"Hello {name}, thank you! We will process your request.")
        # يمكن هنا حفظ البيانات في CSV
        # df_clients.to_csv("clients.csv", index=False)

# Chatbox الأسئلة
user_input = st.text_input("Ask a question about our projects:")

if user_input:
    prompt = f"""
    You are a sales agent for HAS Real Estate company in Jordan.
    Answer the question concisely and politely. 
    Also, suggest if the client is high, medium or low intent based on the question and budget.
    Question: {user_input}
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=0.3
    )
    answer = response.choices[0].message.content
    st.write(answer)