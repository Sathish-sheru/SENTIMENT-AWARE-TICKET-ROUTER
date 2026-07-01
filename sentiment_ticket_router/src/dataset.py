import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocessing import clean_text
from src.features import add_features
from src.config import *

def load_data():
    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["Ticket Description", "Ticket Priority"])

    df["clean_text"] = df["Ticket Description"].apply(clean_text)
    df = add_features(df)

    priority_map = {'Low':0,'Medium':1,'High':2,'Critical':3}
    df["target"] = df["Ticket Priority"].map(priority_map)

    return df

def split_data(df):
    X = df["clean_text"]
    y = df["target"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE, stratify=y_temp, random_state=RANDOM_STATE
    )

    return X_train, X_val, X_test, y_train, y_val, y_test