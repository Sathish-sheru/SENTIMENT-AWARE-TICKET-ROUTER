import mlflow.pyfunc
from src.config import REVERSE_PRIORITY_MAP, MLFLOW_TRACKING_URI

MODEL_URI = "models:/TicketPriorityBERT/latest"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

model = mlflow.pyfunc.load_model(MODEL_URI)

def predict_bert(text):
    pred = model.predict([text])[0]
    return REVERSE_PRIORITY_MAP[int(pred)]