from src.logger import logger
from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.model_builder import model_builder
from src.model_predictor import model_predictor
from src.model_evaluator import model_evaluator
import pickle 
import joblib 


def main():

    try:

        logger.info("Starting MLOps Pipeline")

        # Step 1: Data Ingestion
        logger.info("Starting Data Ingestion")

        df = data_ingestion()

        logger.info(
            f"Data Ingestion Completed: {df.shape}"
        )

        # Step 2: Data Preprocessing
        logger.info("Starting Data Preprocessing")

        (
            X_train_resample,
            X_test_transform,
            y_train_resample,
            y_test
        ) = data_preprocessing(df)

        logger.info("Data Preprocessing Completed")

       # Step3: Model Building
        logger.info("Starting Model Building")

        automl = model_builder(X_train_resample, y_train_resample)

        logger.info("Model Building Completed")
        
        # Step4: Model Prediction
        logger.info("Starting Model Prediction")
        y_pred = model_predictor(X_test_transform)
        logger.info("Model Prediction Completed")
        
        # Step5: Model Evaluation
        logger.info("Starting Model Evaluation")
        accuracy, precision, recall, f1, report = model_evaluator(y_test, y_pred)
        logger.info("Model Evaluation Completed")
        
    except Exception as e:
        logger.exception(f"An error occurred in the MLOps pipeline: {e}")
        raise
    
main()