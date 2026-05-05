import streamlit as st
import joblib
import pandas as pd

# Load model + vectorizer
model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Load dataset (for suggestions)
df = pd.read_csv("data/Dataset.csv", encoding="latin1")

# Clean dataset
df = df[['Restaurant Name', 'City', 'Cuisines']].dropna()

# Page config
st.set_page_config(page_title="Cuisine Classifier", page_icon="🍽️")

# ---------- TITLE ----------
st.title("🍽️ Cuisine Classification System")
st.caption("Smart restaurant cuisine prediction using ML")

# ---------- SIDEBAR (DATA PREVIEW) ----------
st.sidebar.header("📊 Dataset Preview")

if st.sidebar.checkbox("Show Sample Data"):
    st.sidebar.dataframe(df.sample(10))

# ---------- MAIN INPUT ----------
restaurant_name = st.text_input("🏪 Enter Restaurant Name")
city = st.text_input("📍 Enter City")

# ---------- 🔥 AUTOSUGGEST FEATURE ----------
if restaurant_name:
    suggestions = df[
        df['Restaurant Name'].str.contains(restaurant_name, case=False)
    ].head(5)

    if not suggestions.empty:
        st.markdown("### 🔎 Suggestions:")
        for _, row in suggestions.iterrows():
            st.write(f"🍴 {row['Restaurant Name']} ({row['City']})")

# ---------- SAMPLE RESTAURANTS ----------
st.markdown("### 🍽️ Try Sample Restaurants")

sample_data = df.sample(5)

cols = st.columns(5)
for i, (_, row) in enumerate(sample_data.iterrows()):
    with cols[i]:
        if st.button(row['Restaurant Name'][:15]):
            restaurant_name = row['Restaurant Name']
            city = row['City']
            st.session_state["selected_name"] = restaurant_name
            st.session_state["selected_city"] = city

# Restore selected values
if "selected_name" in st.session_state:
    restaurant_name = st.session_state["selected_name"]
    city = st.session_state["selected_city"]

# ---------- PREDICT ----------
if st.button("🔍 Predict Cuisine"):
    if restaurant_name and city:
        text = (restaurant_name + " " + city).lower()
        X = vectorizer.transform([text])
        prediction = model.predict(X)[0]

        st.success(f"🍴 Predicted Cuisine: **{prediction}**")
    else:
        st.warning("Please enter both fields!")

# ---------- SHOW MORE DATA ----------
st.markdown("### 📋 Browse Restaurants")

if st.checkbox("Show more restaurants"):
    st.dataframe(df.head(20))