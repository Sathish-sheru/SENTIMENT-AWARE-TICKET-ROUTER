import os

# =========================
# PATHS
# =========================

DATA_PATH = "data/customer_support_tickets.csv"

MODEL_PATH = "models/svm_pipeline.pkl"

# =========================
# MONITORING
# =========================

MONITORING_DIR = "monitoring"

os.makedirs(MONITORING_DIR, exist_ok=True)

REFERENCE_PATH = os.path.join(
    MONITORING_DIR,
    "reference.csv"
)

# =========================
# MLFLOW
# =========================

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://mlflow:5000",
    # "http://127.0.0.1:5000"
)

MLFLOW_MODEL_NAME = "TicketPriorityModel"

MODEL_URI = f"models:/{MLFLOW_MODEL_NAME}/latest"

MLFLOW_EXPERIMENT = "ticket_router"

# =========================
# MODEL PARAMS
# =========================

TFIDF_MAX_FEATURES = 6000

TEST_SIZE = 0.3
VAL_SIZE = 0.5
RANDOM_STATE = 42

# =========================
# API
# =========================

API_HOST = "0.0.0.0"
API_PORT = 8000

# =========================
# LABELS
# =========================

PRIORITY_MAP = {
    "Low": 0,
    "Medium": 1,
    "High": 2,
    "Critical": 3
}

REVERSE_PRIORITY_MAP = {
    v: k for k, v in PRIORITY_MAP.items()
}

# =========================
# BERT
# =========================

BERT_MODEL_NAME = "bert-base-uncased"

BERT_MODEL_PATH = "models/bert_model"

EPOCHS = 3
BATCH_SIZE = 32
MAX_LEN = 128
