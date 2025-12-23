import pandas as pd
from sklearn.model_selection import train_test_split

def encode_categoricals(df):
    return pd.get_dummies(df, drop_first=True)

def split_data(df, target_col, test_size, random_state):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
