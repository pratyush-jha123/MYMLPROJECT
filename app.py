import streamlit as st
import pickle
import numpy as np


model=pickle.load(open('logistic_model.pkl','rb'))

st.title("🌼Iris Flower Prediction")

sepal_length=st.number_input('Sepal Length')
sepal_width=st.number_input('Sepal Width')
petal_length=st.number_input('Petal Length')
petal_width=st.number_input('petal Width')


if st.button("Predict"):
    feature=np.array([[sepal_length,sepal_width, petal_length, petal_width]])

    prediction=model.predict(feature)
    st.success(f'Predicted class: {prediction[0]}')
