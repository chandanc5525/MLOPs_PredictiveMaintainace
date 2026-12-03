from src.logger import logger  
from pathlib import Path 
from sklearn.metrics import classification_report, confusion_matrix,accuracy_score,precision_score,recall_score,f1_score


# Define base path for the project
path_lib = Path(__file__).parent.parent

# Define paths for logs and models
path_logs = path_lib / "logs"
path_models = path_lib / "models"

# Ensure directories exist
path_logs.mkdir(parents=True, exist_ok=True)
path_models.mkdir(parents=True, exist_ok=True)


def model_evaluator(y_test, y_pred):
    try:
        accuracy = accuracy_score(y_test, y_pred) #(actual value,predicted value)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        logger.info(f"Model Evaluation Metrics:\nAccuracy: {accuracy}\nPrecision: {precision}\nRecall: {recall}\nF1 Score: {f1}\nClassification Report:\n{report}")
        return {accuracy, precision, recall, f1, report}
    
         
    except Exception as e:
        logger.exception(f'An error occurred during model evaluation: {e}') 
    raise 


