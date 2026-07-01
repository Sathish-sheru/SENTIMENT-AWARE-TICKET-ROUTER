from sklearn.metrics import classification_report

def evaluate(model, X, y):
    preds = model.predict(X)
    print(classification_report(y, preds))