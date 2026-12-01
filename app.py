import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

df = pd.read_csv("segmented_customers.csv")

st.set_page_config(page_title="Customer Segmentation", layout="wide")



with st.sidebar:
    st.title("Customer Segmentation")
    #st.image('logo.png', width = 180)
    st.write("K-Means Clustering")
    st.write("---")

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

st.title("Customer Segmentation Dashboard")
st.write("Analyze customer income and spending behaviour.")

st.write("---")

col1, col2 = st.columns(2)



st.write("###  Enter Customer Details")

with st.container(border=True):

    col1, col2 = st.columns(2)

    with col1:
        Annual_Income = st.number_input("💰 Annual Income (k$)", min_value=0.0, max_value=200.0, value=50.0)

    with col2:
        Spending_Score = st.number_input("🛒 Spending Score (1-100)", min_value=1.0, max_value=100.0, value=50.0)

new_data = pd.DataFrame({
    "Annual Income (k$)": [Annual_Income],
    "Spending Score (1-100)": [Spending_Score]
})

st.write("---")

# predictions

if st.button("✨ Predict Customer Segment"):

    scaled_data = scaler.transform(new_data)

    prediction = model.predict(scaled_data)[0]

    st.success(f"Customer belongs to Cluster {prediction}")

    # prediction plot

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(data=df, x="Annual Income (k$)", y="Spending Score (1-100)", hue="Cluster", palette="rainbow", ax=ax)

    ax.scatter(Annual_Income, Spending_Score, color="red", marker="*", s=300, label="New Customer")

    ax.set_title(f"Customer Prediction - Cluster {prediction}")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")

    ax.legend()

    st.pyplot(fig)