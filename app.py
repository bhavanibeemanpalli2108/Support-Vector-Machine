# importing the necessary libraries
import streamlit as st
import numpy as np
import pandas as pd
import os
import seaborn as sns
import matplotlib.pyplot as plt
import requests
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# logger
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")
    

# Session state initialization
if "cleaned_saved" not in st.session_state:
    st.session_state.cleaned_saved = False
    

# Folder setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEANED_DIR, exist_ok=True)

# logs
log("Application started")
log(f"RAW_DIR= {RAW_DIR}")
log(f"CLEANED_DIR= {CLEANED_DIR}")

# Page configuration
st.set_page_config("End-To-End SVM", layout="wide")
st.title("End-To-End SVM Platform")

# Sidebar : Model Settings
st.sidebar.header("SVM Settings")
kernel = st.sidebar.selectbox("Kernel", {'linear', 'rbf', 'sigmoid', 'poly', 'precomputed'})

C = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0)
gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"])

log(f"SVM Settings ---> Kernel = {kernel}, C={C}, Gamma={gamma}")

# Step 1: Data Ingestion
st.header("Step 1: Data Ingestion")
log("Step-1 started: Data Ingestion")

option = st.radio("Choose data source", ["Download Dataset", "Upload Dataset (in .csv)"])

df = None
raw_path = None

if option == "Download Dataset":
    if st.button("Download Iris dataset"):
        log("Downloading Iris dataset...")
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        response = requests.get(url)

        raw_path = os.path.join(RAW_DIR, "iris.csv")
        with open(raw_path, "wb") as f:
            f.write(response.content)

        df = pd.read_csv(raw_path)
        st.success("Dataset downloaded successfully!")
        log(f"Iris dataset saved at {raw_path}")

if option == "Upload Dataset (in .csv)":
    uploaded_file = st.file_uploader("Upload the dataset", type=["csv"])
    if uploaded_file:
        raw_path = os.path.join(RAW_DIR, uploaded_file.name)
        with open(raw_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        df = pd.read_csv(raw_path)
        st.success("File uploaded successfully!")
        log(f"Uploaded data saved at {raw_path}")

#########################################################################################

# Step 2: EDA
if df is not None:
    st.header("Step 2: Exploratory Data Analysis")
    log("Step-2 started: EDA")

    st.dataframe(df.head())
    st.write("Shape:", df.shape)
    st.write("Missing values:", df.isnull().sum())

    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="Blues", ax=ax)
    st.pyplot(fig)

    log("EDA completed")
else:
    st.info("Please complete Step 1 (Data Ingestion)")

#########################################################################################

# Step 3: Data Cleaning
if df is not None:
    st.header("Step 3: Data Cleaning")
    strategy = st.selectbox("Missing values Strategy", ["Mean", "Median", "Drop Rows"])

    df_clean = df.copy()

    if strategy == "Drop Rows":
        df_clean = df_clean.dropna()
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy == "Mean":
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    st.session_state.df_clean = df_clean
    st.success("Data cleaning completed!")

#########################################################################################

# Step 4: Save cleaned Data
if st.button("Save cleaned dataset"):
    if "df_clean" not in st.session_state or st.session_state.df_clean is None:
        st.error("No cleaned data found. Please complete Step 3 first.")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_filename = f"cleaned_dataset_{timestamp}.csv"
        clean_path = os.path.join(CLEANED_DIR, clean_filename)

        st.session_state.df_clean.to_csv(clean_path, index=False)
        st.success("Cleaned dataset saved!")
        st.info(f"Saved at: {clean_path}")
        log(f"Cleaned dataset saved at {clean_path}")

#########################################################################################

# Step 5: Load cleaned dataset
st.header("Step 5: Load Cleaned Dataset")

clean_files = os.listdir(CLEANED_DIR)
if not clean_files:
    st.warning("No cleaned datasets found! Please save one in Step 4.")
else:
    selected = st.selectbox("Select cleaned dataset", clean_files)
    df_model = pd.read_csv(os.path.join(CLEANED_DIR, selected))

    st.success(f"Loaded dataset: {selected}")
    st.dataframe(df_model.head())

#########################################################################################

# Step 6: Train SVM
if 'df_model' in locals():
    st.header("Step 6: Train SVM")
    log("Step-6 started")

    target = st.selectbox("Select target column", df_model.columns)
    y = df_model[target]

    if y.dtype == "object":
        y = LabelEncoder().fit_transform(y)

    x = df_model.drop(columns=[target])
    x = x.select_dtypes(include=np.number)

    if x.empty:
        st.error("No numeric features available for training")
        st.stop()

    scaler = StandardScaler()
    x = scaler.fit_transform(x)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42
    )

    model = SVC(kernel=kernel, C=C, gamma=gamma)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    st.success(f"Accuracy: {acc:.2f}")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    st.pyplot(fig)
