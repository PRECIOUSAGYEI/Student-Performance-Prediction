import streamlit as st
import pandas as pd
import joblib as jl

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)



model = jl.load("trained_model.pkl")
st.title("Student Performance Prediction System")
st.write("This application uses a Decision Tree machine learning model to predict whether a student is likely to pass or fail based on their academic and personal information.")

st.subheader("Personal Information")
age=st.number_input("Enter Age",min_value=15,max_value=60)

gender=st.selectbox("Gender",["Male","Female"])

programme=st.selectbox("Programme",["Computer Engineering", "Computer Science", "Information Technology"])

st.subheader("Academic Information")
attendance_percentage=st.slider("Attendance Percentage",min_value=0.0,max_value=100.0)

study_hours=st.number_input("Study Hours Per Week",min_value=0,max_value=100)

previous_gpa=st.number_input("Previous GPA",min_value=1,max_value=4)

assignment_score=st.slider("Assignment Score",min_value=0,max_value=100)

st.subheader("Other Information")
internet_access=st.selectbox("Internet Access",["Yes","No"])

participation_level=st.selectbox("Participation Level",["High","Medium","Low"])

sleep_hours=st.number_input("Sleep Hours",min_value=0,max_value=24)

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

predict_button= st.button("Predict Student Performance")

if predict_button:
    prediction = model.predict(input_data)[0]
    if prediction=="Pass":
       st.success("Congratulations! The student is predicted to PASS.")
    else:
        st.error("The student is predicted to FAIL.")



st.info("This application is for academic demonstration purposes only. Predictions are not guaranteed and should not be used as the sole basis for academic decisions.")