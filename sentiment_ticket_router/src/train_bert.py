import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import mlflow
import mlflow.pyfunc
from transformers import BertTokenizer, BertForSequenceClassification
from src.dataset import load_data, split_data
from src.config import *
from warnings import simplefilter
simplefilter('ignore')

class TicketDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts.tolist()
        self.labels = labels.tolist()
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "label": torch.tensor(self.labels[idx])
        }


# Custom MLflow wrapper
class BertWrapper(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        from transformers import BertTokenizer, BertForSequenceClassification

        self.tokenizer = BertTokenizer.from_pretrained(context.artifacts["model_path"])
        self.model = BertForSequenceClassification.from_pretrained(context.artifacts["model_path"])
        self.model.eval()

    def predict(self, context, model_input):
        import torch

        texts = model_input.tolist()

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LEN
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        preds = outputs.logits.argmax(dim=1).numpy()
        return preds


def train_bert():

    print("Training started")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("bert_ticket_router")

    with mlflow.start_run():

        print("Loading data...")
        df = load_data()

        X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

        print("Loading model...")
        tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
        model = BertForSequenceClassification.from_pretrained(
            BERT_MODEL_NAME, num_labels=4
        )

        train_ds = TicketDataset(X_train, y_train, tokenizer)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        optimizer = AdamW(model.parameters(), lr=2e-5)

        print("Training loop starting...")
        model.train()

        for epoch in range(EPOCHS):
            print(f"Epoch {epoch+1} started")

            for i, batch in enumerate(train_loader):

                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["label"]
                )

                loss = outputs.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if i % 50 == 0:
                    print(f"Step {i}, Loss: {loss.item()}")

        print("Saving model...")
        model.save_pretrained(BERT_MODEL_PATH)
        tokenizer.save_pretrained(BERT_MODEL_PATH)

        print("Logging to MLflow...")
        mlflow.pyfunc.log_model(
            artifact_path="bert_model",
            python_model=BertWrapper(),
            artifacts={"model_path": BERT_MODEL_PATH},
            registered_model_name="TicketPriorityBERT"
        )

        print("BERT model trained & registered")
if __name__ == "__main__":
    train_bert()