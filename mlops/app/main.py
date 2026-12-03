import streamlit as st 
from pathlib import Path
import pickle
import joblib


# Define PATHS for logs and models
path_lib = Path(__file__).parent.parent

# Define paths for logs and models
path_logs = path_lib / "logs"
path_models = path_lib / "models"

# Ensure directories exist
path_logs.mkdir(parents=True, exist_ok=True)
path_models.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Model Evaluation", page_icon=":bar_chart:", layout="wide")

st.title("Model Evaluation Metrics")

st.sidebar.header("Model Evaluation")

st.sidebar.write("This section allows you to evaluate the performance of your trained model using various metrics.")

# laod the pickle file 

def load_model_and_data(model_path = path_models/'best_model.pkl'):
    try:
        # Load the model
        model_path = path_models / "model.pkl"
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    
    except Exception as e:
        