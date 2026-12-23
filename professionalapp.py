import streamlit as st
import pandas as pd
import joblib as jl

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# LOAD MODEL
model = jl.load("trained_model.pkl")

# CUSTOM DESIGN
st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111C30;
}

h1, h2, h3 {
    color: #F1F5F9;
}

p, label {
    color: #CBD5E1;
}

.dashboard-header {
    background: linear-gradient(120deg, #142B4A, #164E63);
    padding: 30px;
    border-radius: 15px;
    margin-bottom: 25px;
    border: 1px solid #2563EB;
}

.dashboard-header h1 {
    color: white;
    font-size: 32px;
}

.dashboard-header p {
    color: #CBD5E1;
}

.result-card {
    background-color: #142B4A;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #2563EB;
    margin-top: 20px;
}

.pass-result {
    color: #34D399;
    font-size: 38px;
    font-weight: bold;
}

.fail-result {
    color: #F87171;
    font-size: 38px;
    font-weight: bold;
}

div.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #0891B2;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# SIDEBAR
st.sidebar.title("🎓 Student Analytics")
st.sidebar.write("Performance Prediction System")

page = st.sidebar.radio(
    "Navigation",
    ["Predict Performance", "About"]
)


# PREDICTION PAGE
if page == "Predict Performance":

    st.markdown("""
    <div class="dashboard-header">
        <h1>Student Performance Dashboard</h1>
        <p>Machine Learning Based Academic Performance Prediction</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("Enter the student's information below to generate a prediction.")

    # PERSONAL INFORMATION
    st.subheader("👤 Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=15, max_value=60)

    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"])

    with col3:
        programme = st.selectbox(
            "Programme",
            ["Computer Engineering", "Computer Science", "Information Technology"]
        )

    # ACADEMIC INFORMATION
    st.subheader("📚 Academic Information")

    col1, col2 = st.columns(2)

    with col1:
        attendance_percentage = st.slider(
            "Attendance Percentage",
            min_value=0.0,
            max_value=100.0
        )

        study_hours = st.number_input(
            "Study Hours Per Week",
            min_value=0,
            max_value=100
        )

        previous_gpa = st.number_input(
            "Previous GPA",
            min_value=1.0,
            max_value=4.0
        )

    with col2:
        assignment_score = st.slider(
            "Assignment Score",
            min_value=0,
            max_value=100
        )

        internet_access = st.selectbox(
            "Internet Access",
            ["Yes", "No"]
        )

        participation_level = st.selectbox(
            "Participation Level",
            ["High", "Medium", "Low"]
        )

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=0,
            max_value=24
        )

    # INPUT DATA
    input_data = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "Programme": [programme],
        "Attendance_Percent": [attendance_percentage],
        "Study_Hours_Per_Week": [study_hours],
        "Previous_GPA": [previous_gpa],
        "Assignment_Score": [assignment_score],
        "Internet_Access": [internet_access],
        "Participation_Level": [participation_level],
        "Sleep_Hours": [sleep_hours]
    })

    st.write("")

    # PREDICTION BUTTON
    predict_button = st.button("🚀 Predict Student Performance")

    if predict_button:

        prediction = model.predict(input_data)[0]

        st.markdown("""
        <div class="result-card">
            <h2>Prediction Result</h2>
        """, unsafe_allow_html=True)

        if prediction == "Pass":
            st.markdown("""
            <p class="pass-result">✓ PASS</p>
            <p>The student is predicted to PASS.</p>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <p class="fail-result">✕ FAIL</p>
            <p>The student is predicted to FAIL.</p>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    st.caption(
        "Powered by Machine Learning | Decision Tree Classifier"
    )

    st.info(
        "Academic demonstration only. Predictions are not guaranteed "
        "and should not be used as the sole basis for academic decisions."
    )


# ABOUT PAGE
else:

    st.markdown("""
    <div class="dashboard-header">
        <h1>About This Application</h1>
        <p>Understanding the Student Performance Prediction System</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Overview")

    st.write(
        "This application uses a Decision Tree machine learning algorithm "
        "to predict whether a student is likely to pass or fail."
    )

    st.subheader("Model Information")

    st.write("Algorithm: Decision Tree Classifier")
    st.write("Dataset: 400 student records")
    st.write("Training and testing split: 80% / 20%")
    st.write("Model accuracy: 58.75%")

    st.subheader("Disclaimer")

    st.write(
        "This application is designed for academic demonstration purposes. "
        "Its predictions are not guaranteed and should not determine "
        "real academic decisions."
    )