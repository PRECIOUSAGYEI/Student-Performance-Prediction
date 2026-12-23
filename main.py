import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import joblib


data=pd.read_excel("Student_Performance_Dataset.xlsx")



X = data.drop(columns=["Student_ID", "Passed_Final_Exam"])
y=data["Passed_Final_Exam"]

numerical_columns=X.select_dtypes(include=["int64","float64"]).columns
categorical_columns=X.select_dtypes(include=["str","object"]).columns



X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

numerical_imputer=SimpleImputer(strategy="median")
categorical_imputer=SimpleImputer(strategy="most_frequent")

numerical_transformer=Pipeline(steps=[("imputer",numerical_imputer)])
categorical_transformer=Pipeline(steps=[("imputer",categorical_imputer),("oneHot",OneHotEncoder(handle_unknown="ignore"))])

preprocessor=ColumnTransformer(transformers=[
    ("num",numerical_transformer,numerical_columns),
    ("cat",categorical_transformer,categorical_columns)
])

classifier=DecisionTreeClassifier(random_state=42)

model=Pipeline(steps=[("preprocessor",preprocessor),("classifier",classifier)])

model.fit(X_train,y_train)
y_pred=model.predict(X_test)

accuracy=accuracy_score(y_test,y_pred)
classification_report=classification_report(y_test,y_pred)
cm=confusion_matrix(y_test,y_pred)

print(accuracy*100)
print(classification_report)
print(cm)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=["Fail", "Pass"],
    display_labels=["Fail", "Pass"],
    cmap="Blues"
)

plt.title("Student Performance Prediction - Confusion Matrix")
plt.show()

joblib.dump(model,"trained_model.pkl")

