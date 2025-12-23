from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from logger import get_logger

logger = get_logger("Evaluation")

def evaluate(models, X_test, y_test):
    results = {}
    best_model_name = None
    best_model = None
    best_accuracy = -1.0

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)

        results[name] = {
            "accuracy": accuracy,
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob)
        }

        logger.info(
            f"{name} | "
            f"Accuracy={accuracy:.3f}, "
            f"Precision={results[name]['precision']:.3f}, "
            f"Recall={results[name]['recall']:.3f}, "
            f"F1={results[name]['f1']:.3f}, "
            f"AUC={results[name]['roc_auc']:.3f}"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = name
            best_model = model

    logger.info(
        f"🏆 Best Model Selected: {best_model_name} "
        f"with Accuracy={best_accuracy:.3f}"
    )

    return best_model_name, best_model, best_accuracy, results
