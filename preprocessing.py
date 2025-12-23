import numpy as np
from sklearn.preprocessing import StandardScaler

def handle_missing(df, numeric_cols):
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    return df

def detect_and_cap_outliers(df, numeric_cols):
    for col in numeric_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[col] = np.clip(df[col], q1 - 1.5*iqr, q3 + 1.5*iqr)
    return df

def scale_features(X_train, X_test):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test)
