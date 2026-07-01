from transformers import BertTokenizer, BertForSequenceClassification
from src.config import BERT_MODEL_NAME, BERT_MODEL_PATH


def load_tokenizer(use_local=False):
    if use_local:
        return BertTokenizer.from_pretrained(BERT_MODEL_PATH)
    return BertTokenizer.from_pretrained(BERT_MODEL_NAME)


def load_model(num_labels, use_local=False):
    if use_local:
        return BertForSequenceClassification.from_pretrained(BERT_MODEL_PATH)

    return BertForSequenceClassification.from_pretrained(
        BERT_MODEL_NAME,
        num_labels=num_labels
    )