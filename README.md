# Student Performance Prediction System

## 1. Project Overview
This project uses machine learning to predict whether a student is likely to pass or fail their final examination based on selected personal and academic information.

## 2. Dataset
The dataset contains 400 student records and 12 columns. It includes information such as age, gender, programme, attendance, study hours, previous GPA, assignment scores and final examination results.

## 3. Machine Learning Algorithm
A Decision Tree Classifier was used to build the prediction model.

## 4. Data Preprocessing
The following preprocessing steps were performed:
- Missing numerical values were filled using the median.
- Missing categorical values were filled using the most frequent value.
- Categorical features were converted into numerical form using One-Hot Encoding.
- The dataset was divided into 80% training data and 20% testing data.

## 5. Model Evaluation
The model achieved an accuracy of 58.75% on the test dataset.

Other evaluation measures included precision, recall and F1-score.

## 6. Application
Streamlit was used to create a web interface where users can enter student information and receive a prediction.

## 7. Limitations
The model has limited predictive performance and should not be used as the sole basis for real academic decisions. The dataset is also relatively small.

## 8. How to Run the Project
1. Install Python.
2. Install the required libraries using:

   pip install -r requirements.txt

3. Run the application using:

   python -m streamlit run app.py

## 9. Disclaimer
This project is for academic demonstration purposes only. Predictions are not guaranteed.