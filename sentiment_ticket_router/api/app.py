from fastapi import FastAPI
from api.schemas import RequestSchema
from src.predict import predict             
# from src.predict_bert import predict_bert    # BERT

import time
import logging

app = FastAPI(title="Sentiment Ticket Router API")

#  Separate loggers
prediction_logger = logging.getLogger("prediction_logger")
prediction_logger.setLevel(logging.INFO)
pred_handler = logging.FileHandler("logs/predictions.log")
prediction_logger.addHandler(pred_handler)

error_logger = logging.getLogger("error_logger")
error_logger.setLevel(logging.ERROR)
err_handler = logging.FileHandler("logs/errors.log")
error_logger.addHandler(err_handler)


# SVM ENDPOINT
@app.post("/predict/svm")
def predict_svm(req: RequestSchema):

    start = time.time()

    try:
        result = predict(req.text)

        latency = time.time() - start

        prediction_logger.info(f"SVM | {req.text} | {result} | {latency}")

        return {
            "model": "SVM",
            "prediction": result,
            "latency": latency
        }

    except Exception as e:
        error_logger.error(f"SVM ERROR: {str(e)}")
        return {"error": "Something went wrong"}


# BERT ENDPOINT
# @app.post("/predict/bert")
# def predict_bert_api(req: RequestSchema):

#     start = time.time()

#     try:
#         result = predict_bert(req.text)

#         latency = time.time() - start

#         prediction_logger.info(f"BERT | {req.text} | {result} | {latency}")

#         return {
#             "model": "BERT",
#             "prediction": result,
#             "latency": latency
#         }

#     except Exception as e:
#         error_logger.error(f"BERT ERROR: {str(e)}")
#         return {"error": "Something went wrong"}