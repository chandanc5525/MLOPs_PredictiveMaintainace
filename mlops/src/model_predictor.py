from src.logger import logger 
from pathlib import Path
import pickle 
import joblib 


# Define base path for the project
path_lib = Path(__file__).parent.parent

# Define paths for logs and models
path_logs = path_lib / "logs"
path_models = path_lib / "models"

# Ensure directories exist
path_logs.mkdir(parents=True, exist_ok=True)
path_models.mkdir(parents=True, exist_ok=True)



def model_predictor(X_test_transform,model_path=path_models):
    try:
        # Deserialize the best model from the saved file
        with open(model_path / 'best_model.pkl', 'rb') as f:
            automl = pickle.load(f)
            
        y_pred = automl.predict(X_test_transform)

        return y_pred
    
    except Exception as e:
        logger.exception(f'An error occurred during model prediction: {e}') 
    raise 
