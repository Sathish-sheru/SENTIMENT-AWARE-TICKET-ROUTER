import mlflow
import mlflow.sklearn
import joblib
from src.dataset import load_data, split_data
from src.model import build_model
import pandas as pd
from src.evaluate import evaluate
from src.config import *

def train():
    
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run():

        df = load_data()
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

        model = build_model()
        model.fit(X_train, y_train)

        evaluate(model, X_val, y_val)

        # =========================
        # SAVE REFERENCE DATA
        # =========================

        reference_df = pd.DataFrame()

        reference_df["prediction_probability"] = model.decision_function(X_train)

        reference_df.to_csv(REFERENCE_PATH, index=False)

        print(f"Reference data saved at: {REFERENCE_PATH}")

        mlflow.log_param("model", "LinearSVC")

        # registering model 
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=MLFLOW_MODEL_NAME
        )

        print("Model trained & registered in MLflow")
if __name__ == "__main__":
    print("Training SVM...")
    train()
