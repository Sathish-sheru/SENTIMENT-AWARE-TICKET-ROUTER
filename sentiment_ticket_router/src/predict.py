import mlflow
import mlflow.pyfunc

from src.config import (
    MODEL_URI,
    REVERSE_PRIORITY_MAP,
    MLFLOW_TRACKING_URI
)

# connect to MLflow server
import os

mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
)

# load registered model
model = mlflow.pyfunc.load_model(MODEL_URI)


def predict(text):

    pred = model.predict([text])[0]

    return REVERSE_PRIORITY_MAP[int(pred)]