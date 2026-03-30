import streamlit as st
import pandas as pd
import random
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Digital Twin PLM", layout="wide")

st.title("🚗 AI Digital Twin for Automotive PLM")

# ---------------- SIDEBAR ----------------
st.sidebar.header("📂 Controls")

uploaded_file = st.sidebar.file_uploader("Upload Dataset", type=["csv"])

component = st.sidebar.selectbox(
    "Select Component",
    ["Engine", "Battery", "Brake"]
)

# ---------------- MAIN ----------------
if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    filtered_df = df[df["Component"] == component]

    X = filtered_df[["Temperature", "Health"]]
    y = filtered_df["Condition"]

    model = DecisionTreeClassifier()
    model.fit(X, y)

    st.success("✅ AI Model Trained")

    tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "📈 Analytics", "📋 Dataset"])

    # ---------------- AUTO INITIAL DATA ----------------
    if "history" not in st.session_state:

        init_data = []

        for _ in range(5):
            temp = random.randint(60, 110)
            health_val = random.randint(60, 100)

            pred = model.predict([[temp, health_val]])[0]

            # smart correction
            if temp < 20:
                pred = "Critical"
            elif temp > 110:
                pred = "Overheat"
            elif health_val < 60:
                pred = "Critical"
            elif health_val < 75:
                pred = "Maintenance"

            init_data.append({
                "Temperature": temp,
                "Health": health_val,
                "Condition": pred
            })

        st.session_state.history = pd.DataFrame(init_data)

    # ---------------- SESSION ----------------
    if "temp" not in st.session_state:
        st.session_state.temp = 90

    if "health" not in st.session_state:
        st.session_state.health = 85

    # ---------------- DASHBOARD ----------------
    with tab1:
        st.subheader(f"🔍 {component} Digital Twin")

        col1, col2 = st.columns(2)

        with col1:
            temperature = st.slider("Temperature (°C)", 0, 150, st.session_state.temp)

        with col2:
            health = st.slider("Health (%)", 0, 100, st.session_state.health)

        # AI prediction
        prediction = model.predict([[temperature, health]])[0]

        # smart correction
        if temperature < 20:
            prediction = "Critical"
        elif temperature > 110:
            prediction = "Overheat"
        elif health < 60:
            prediction = "Critical"
        elif health < 75:
            prediction = "Maintenance"

        st.subheader("🤖 AI Prediction")

        if prediction == "Normal":
            st.success("✅ Normal Condition")
            confidence = 95
        elif prediction == "Maintenance":
            st.warning("⚠️ Maintenance Required")
            confidence = 80
        elif prediction == "Overheat":
            st.error("🔥 Overheating Detected")
            confidence = 85
        else:
            st.error("🚨 Critical Failure")
            confidence = 98

        # risk meter
        st.subheader("📊 Risk Level")
        risk = 100 - health
        st.progress(risk)

        st.write(f"🔍 AI Confidence: **{confidence}%**")

        # PLM stage
        if prediction in ["Maintenance", "Critical"]:
            stage = "Maintenance"
        elif prediction == "Overheat":
            stage = "Operation (Risk)"
        else:
            stage = "Operation"

        st.write(f"🔄 PLM Stage: **{stage}**")

        # ---------------- AI ANALYSIS ----------------
        st.subheader("🧠 AI Analysis")

        if prediction == "Normal":
            analysis = f"""
The {component} is operating efficiently with temperature at {temperature}°C 
and health at {health}%. The system shows stable performance with minimal risk. 
This indicates optimal functioning in the Operation stage of PLM.
"""
        elif prediction == "Maintenance":
            analysis = f"""
The {component} shows early degradation. Temperature is {temperature}°C and health is {health}%. 
Preventive maintenance is recommended to avoid failures.
"""
        elif prediction == "Overheat":
            analysis = f"""
The {component} is under thermal stress at {temperature}°C. Immediate cooling 
or load reduction is required.
"""
        else:
            analysis = f"""
The {component} is in a critical condition. Immediate shutdown and repair are required.
"""

        st.write(analysis)

        # ---------------- ADD TO HISTORY ----------------
        new_row = pd.DataFrame({
            "Temperature": [temperature],
            "Health": [health],
            "Condition": [prediction]
        })

        st.session_state.history = pd.concat(
            [st.session_state.history, new_row],
            ignore_index=True
        )

        # buttons
        col1, col2 = st.columns(2)

        with col1:
            if st.button("🔄 Simulate"):
                st.session_state.temp += random.randint(-10, 10)
                st.session_state.health += random.randint(-5, 3)
                st.session_state.health = max(0, min(100, st.session_state.health))

        with col2:
            if st.button("🗑 Reset Graph"):
                st.session_state.history = st.session_state.history.head(5)

    # ---------------- ANALYTICS ----------------
    with tab2:
        st.subheader("📈 Performance Trends")

        st.line_chart(st.session_state.history[["Temperature", "Health"]])

        st.subheader("📊 Condition Distribution")

        st.bar_chart(st.session_state.history["Condition"].value_counts())

    # ---------------- DATASET ----------------
    with tab3:
        st.subheader("📋 Uploaded Dataset")
        st.dataframe(df)

else:
    st.warning("⬅️ Upload dataset to start")