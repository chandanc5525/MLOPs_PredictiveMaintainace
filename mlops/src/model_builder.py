from src.logger import logger 
from flaml import AutoML 
from pathlib import Path 
import pickle
import joblib 


# Define the base path for the project
path_lib = Path(__file__).parent.parent

# Define paths for logs and models
path_logs = path_lib / "logs"
path_models = path_lib / "models"

# Ensure directories exist
path_logs.mkdir(parents=True, exist_ok=True)
path_models.mkdir(parents=True, exist_ok=True)


def model_builder(X_train_resample,
                  y_train_resample):
    try:
        automl = AutoML() 
        
        automl_settings = {
        "time_budget": 60, # Work for 60 seconds
        "metric": 'accuracy',
        "task": 'classification',
        "log_file_name": path_logs/'flaml.log'
    }
        
        automl.fit(X_train_resample, 
                   y_train_resample, 
                **automl_settings)  # fit is always on seen data 
        
        # Save the best model
        path_model = path_models / 'best_model.pkl'

        # Save the model using pickle
        with open(path_model, 'wb') as f:
            pickle.dump(automl.model, f)
            
               
        # return
        return automl
        
    except Exception as e:
        logger.exception(f'An error occurred during model building: {e}') 
    raise 

 


