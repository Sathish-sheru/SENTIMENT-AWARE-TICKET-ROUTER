from src.train import train
from src.train_bert import train_bert

if __name__ == "__main__":
    print("Training SVM...")
    train()

    # print("Training BERT...")
    # train_bert()

    print("All models trained!")