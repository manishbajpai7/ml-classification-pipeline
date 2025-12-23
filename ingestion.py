import pandas as pd
from logger import get_logger
from exceptions import DataIngestionError, SchemaValidationError

logger = get_logger("Ingestion")

def load_csv(path):
    try:
        df = pd.read_csv(path)
        if df.empty:
            raise DataIngestionError("CSV is empty")
        logger.info(f"Loaded CSV {df.shape}")
        return df
    except Exception as e:
        raise DataIngestionError(e)

def validate_schema(df, params):
    expected = (
        params["data"]["numeric_columns"]
        + params["data"]["categorical_columns"]
        + [params["data"]["target_column"]]
    )
    missing = set(expected) - set(df.columns)
    if missing:
        raise SchemaValidationError(f"Missing columns: {missing}")
