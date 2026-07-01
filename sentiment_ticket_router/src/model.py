from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from src.config import TFIDF_MAX_FEATURES

def build_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)),
        ("clf", LinearSVC())
    ])