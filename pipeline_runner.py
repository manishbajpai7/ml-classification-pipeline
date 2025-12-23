from config_loader import load_params
from ingestion import load_csv, validate_schema
from preprocessing import handle_missing, detect_and_cap_outliers, scale_features
from feature_engineering import encode_categoricals, split_data
from model_training import train_models
from evaluation import evaluate


def main():
    # --------------------------------------------------
    # Load configuration
    # --------------------------------------------------
    params = load_params()

    # --------------------------------------------------
    # Data ingestion & validation
    # --------------------------------------------------
    df = load_csv(params["data"]["input_path"])
    validate_schema(df, params)

    # --------------------------------------------------
    # Preprocessing
    # --------------------------------------------------
    df = handle_missing(df, params["data"]["numeric_columns"])
    df = detect_and_cap_outliers(df, params["data"]["numeric_columns"])
    df = encode_categoricals(df)

    # --------------------------------------------------
    # Train / Test split
    # --------------------------------------------------
    X_train, X_test, y_train, y_test = split_data(
        df,
        params["data"]["target_column"],
        params["split"]["test_size"],
        params["split"]["random_state"]
    )

    # --------------------------------------------------
    # Feature scaling
    # --------------------------------------------------
    X_train, X_test = scale_features(X_train, X_test)

    # --------------------------------------------------
    # Model training (multiple algorithms)
    # --------------------------------------------------
    models = train_models(
        X_train,
        y_train,
        params["model"]["cv_folds"],
        params["model"]["scoring"]
    )

    # --------------------------------------------------
    # Model evaluation & best model selection
    # --------------------------------------------------
    best_model_name, best_model, best_accuracy, results = evaluate(
        models, X_test, y_test
    )

    # --------------------------------------------------
    # Final output
    # --------------------------------------------------
    print("\n================ FINAL MODEL SELECTION ================\n")
    print(f"Best Model      : {best_model_name}")
    print(f"Best Accuracy   : {best_accuracy:.3f}\n")

    print("Detailed Metrics:")
    for metric, value in results[best_model_name].items():
        print(f"{metric.capitalize():<12}: {value:.3f}")

    print("\n=======================================================\n")


if __name__ == "__main__":
    main()
