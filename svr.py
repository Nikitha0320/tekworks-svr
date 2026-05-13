import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
df=pd.read_csv("insurance.csv")
df.head()
# handle outliers in bmi and charges columns
Q1_bmi = df['bmi'].quantile(0.25)
Q3_bmi = df['bmi'].quantile(0.75)
IQR_bmi = Q3_bmi - Q1_bmi
lower_bound_bmi = Q1_bmi - 1.5 * IQR_bmi
upper_bound_bmi = Q3_bmi + 1.5 * IQR_bmi

Q1_charges = df['charges'].quantile(0.25)
Q3_charges = df['charges'].quantile(0.75)
IQR_charges = Q3_charges - Q1_charges
lower_bound_charges = Q1_charges - 1.5 * IQR_charges
upper_bound_charges = Q3_charges + 1.5 * IQR_charges
df = df[(df['bmi'] >= lower_bound_bmi) & (df['bmi'] <= upper_bound_bmi)]
df = df[(df['charges'] >= lower_bound_charges) & (df['charges'] <= upper_bound_charges)]
df['charges'] = np.log(df['charges'])

# Fit separate LabelEncoders for each categorical column on original string values
from sklearn.preprocessing import LabelEncoder
le_sex = LabelEncoder()
le_sex.fit(df['sex'])
le_smoker = LabelEncoder()
le_smoker.fit(df['smoker'])
le_region = LabelEncoder()
le_region.fit(df['region'])

# Now encode the columns using the fitted encoders
df['sex'] = le_sex.transform(df['sex'])
df['smoker'] = le_smoker.transform(df['smoker'])
df['region'] = le_region.transform(df['region'])
df.head()


x=df.drop('charges', axis=1)
y=df['charges']

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=39)

from sklearn.svm import SVR

svr_model = SVR(
    kernel='rbf',
    C=1000,
    gamma=0.01,
    epsilon=0.1
)

svr_model.fit(x_train, y_train)
y_pred_svr = svr_model.predict(x_test)

from sklearn.metrics import mean_squared_error, r2_score
mse_svr = mean_squared_error(y_test, y_pred_svr)
r2_svr = r2_score(y_test, y_pred_svr)
print("SVR Mean Squared Error:", mse_svr)
print("SVR R^2 Score:", r2_svr)
print("SVR Training Accuracy:", svr_model.score(x_train, y_train))
print("SVR Testing Accuracy:", svr_model.score(x_test, y_test))

# build streamlit app to predict insurance charges using SVR model
import streamlit as st
st.title("Insurance Charges Prediction using SVR")
age = st.number_input("Age", min_value=0, max_value=100, value=30)
sex = st.selectbox("Sex", options=['male', 'female'])
bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0)
children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoker", options=['yes', 'no'])
region = st.selectbox("Region", options=['southwest', 'southeast', 'northwest', 'northeast'])
if st.button("Predict Charges"):
    input_data = pd.DataFrame({
           'age': [age],
           'sex': [le_sex.transform([sex])[0]],
           'bmi': [bmi],
           'children': [children],
           'smoker': [le_smoker.transform([smoker])[0]],
           'region': [le_region.transform([region])[0]]
    })
    predicted_charges = svr_model.predict(input_data)
    st.write("Predicted Insurance Charges:", np.exp(predicted_charges[0]))

