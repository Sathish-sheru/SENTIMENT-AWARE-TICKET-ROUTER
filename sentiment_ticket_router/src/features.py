def add_features(df):
    df["text_length"] = df["Ticket Description"].apply(len)
    df["num_exclamation"] = df["Ticket Description"].apply(lambda x: x.count("!"))
    df["num_question"] = df["Ticket Description"].apply(lambda x: x.count("?"))
    return df