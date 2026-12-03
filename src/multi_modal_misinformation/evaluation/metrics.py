import numpy as np 
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]: 
    y_pred = np.argmax(probs, axis=1) 
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)), 
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if probs.shape[1] == 2:
        try: 
            metrics["roc_auc"] = float(roc_auc_score(y_true, probs[:, 1]))
        except ValueError:
            metrics["roc_auc"] = 0.0 
    return metrics 

def format_report(y_true: np.ndarray, probs: np.ndarray) -> tuple[str, np.ndarray]: 
    y_pred = np.argmax(probs, axis=1) 
    report = classification_report(y_true, y_pred, digits=4, zero_division=0) 
    confusion = confusion_matrix(y_true, y_pred) 
    return report, confusion 

