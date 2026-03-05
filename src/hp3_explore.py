import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_curve
from itertools import combinations


def load_data():
    """Load original 13 contact features."""
    sequences_df = pd.read_csv("data/rt_sequences.csv")
    features_df = pd.read_csv("data/handcrafted_features.csv")
    features_df = (
        features_df.set_index("rt_name").reindex(sequences_df["rt_name"]).reset_index()
    )

    contact_cols = [
        c
        for c in features_df.columns
        if "hbond" in c.lower() or "hydrophobic" in c.lower()
    ]

    X = features_df[contact_cols].values
    y = sequences_df["active"].values
    families = sequences_df["rt_family"].values
    rt_names = sequences_df["rt_name"].values

    return X, y, families, rt_names, contact_cols


def lofo_cv(X, y, families, model_class, model_kwargs, threshold_optimize=True):
    """Generic LOFO-CV with any model."""
    unique_families = np.unique(families)
    all_predictions = np.zeros(len(y))
    all_scores = np.zeros(len(y))

    for family in unique_families:
        test_mask = families == family
        train_mask = ~test_mask

        if len(np.unique(y[train_mask])) < 2:
            continue

        X_train, X_test = X[train_mask], X[test_mask]
        y_train = y[train_mask]

        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = model_class(**model_kwargs)
        model.fit(X_train, y_train)

        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]
            train_scores = model.predict_proba(X_train)[:, 1]
        else:
            scores = model.decision_function(X_test)
            train_scores = model.decision_function(X_train)
            # Normalize to [0, 1]
            scores = 1 / (1 + np.exp(-scores))
            train_scores = 1 / (1 + np.exp(-train_scores))

        if threshold_optimize:
            precisions, recalls, thresholds = precision_recall_curve(
                y_train, train_scores
            )
            f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
            optimal_idx = np.argmax(f1_scores)
            optimal_threshold = (
                thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
            )
        else:
            optimal_threshold = 0.5

        preds = (scores >= optimal_threshold).astype(int)
        all_predictions[test_mask] = preds
        all_scores[test_mask] = scores

    return all_predictions, all_scores


def evaluate(y_true, predictions, families):
    f1 = f1_score(y_true, predictions)
    retro_mask = families == "Retroviral"
    retro_tp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 1))
    retro_fp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 0))
    tp = np.sum((predictions == 1) & (y_true == 1))
    fp = np.sum((predictions == 1) & (y_true == 0))
    fn = np.sum((predictions == 0) & (y_true == 1))
    tn = np.sum((predictions == 0) & (y_true == 0))
    return {
        "f1": f1,
        "retro_tp": retro_tp,
        "retro_fp": retro_fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def main():
    X, y, families, rt_names, feature_names = load_data()

    print("=" * 70)
    print("HP3: Model & Feature Selection Exploration")
    print("=" * 70)

    results = []
    best_f1 = 0
    best_config = None
    best_predictions = None
    best_scores = None

    # 1. SVM with different kernels
    print("\n--- SVM Kernels ---")
    kernels = [
        (
            "RBF (baseline)",
            {
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
                "probability": True,
                "random_state": 42,
            },
        ),
        (
            "Poly degree 2",
            {
                "kernel": "poly",
                "degree": 2,
                "C": 1.0,
                "gamma": "scale",
                "probability": True,
                "random_state": 42,
            },
        ),
        (
            "Poly degree 3",
            {
                "kernel": "poly",
                "degree": 3,
                "C": 1.0,
                "gamma": "scale",
                "probability": True,
                "random_state": 42,
            },
        ),
        (
            "Sigmoid",
            {
                "kernel": "sigmoid",
                "C": 1.0,
                "gamma": "scale",
                "probability": True,
                "random_state": 42,
            },
        ),
        (
            "Linear",
            {"kernel": "linear", "C": 1.0, "probability": True, "random_state": 42},
        ),
    ]

    for name, kwargs in kernels:
        preds, scores = lofo_cv(X, y, families, SVC, kwargs)
        metrics = evaluate(y, preds, families)
        print(
            f"  {name:20s} F1={metrics['f1']:.3f}  RetroTP={metrics['retro_tp']}/12  FP={metrics['retro_fp']}"
        )
        results.append(
            {
                "config": f"SVM {name}",
                "f1": metrics["f1"],
                "retro_tp": metrics["retro_tp"],
                "retro_fp": metrics["retro_fp"],
            }
        )
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_config = f"SVM {name}"
            best_predictions = preds
            best_scores = scores

    # 2. Logistic Regression with different regularization
    print("\n--- Logistic Regression ---")
    logreg_configs = [
        (
            "L2 C=1.0",
            {
                "C": 1.0,
                "penalty": "l2",
                "solver": "lbfgs",
                "max_iter": 1000,
                "random_state": 42,
            },
        ),
        (
            "L2 C=0.1",
            {
                "C": 0.1,
                "penalty": "l2",
                "solver": "lbfgs",
                "max_iter": 1000,
                "random_state": 42,
            },
        ),
        (
            "L1 C=1.0",
            {
                "C": 1.0,
                "penalty": "l1",
                "solver": "liblinear",
                "max_iter": 1000,
                "random_state": 42,
            },
        ),
        (
            "L1 C=0.1",
            {
                "C": 0.1,
                "penalty": "l1",
                "solver": "liblinear",
                "max_iter": 1000,
                "random_state": 42,
            },
        ),
    ]

    for name, kwargs in logreg_configs:
        preds, scores = lofo_cv(X, y, families, LogisticRegression, kwargs)
        metrics = evaluate(y, preds, families)
        print(
            f"  {name:20s} F1={metrics['f1']:.3f}  RetroTP={metrics['retro_tp']}/12  FP={metrics['retro_fp']}"
        )
        results.append(
            {
                "config": f"LR {name}",
                "f1": metrics["f1"],
                "retro_tp": metrics["retro_tp"],
                "retro_fp": metrics["retro_fp"],
            }
        )
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_config = f"LR {name}"
            best_predictions = preds
            best_scores = scores

    # 3. Feature selection - try removing each feature
    print("\n--- Feature Ablation (removing one at a time) ---")
    baseline_preds, baseline_scores = lofo_cv(
        X,
        y,
        families,
        SVC,
        {
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            "probability": True,
            "random_state": 42,
        },
    )
    baseline_metrics = evaluate(y, baseline_preds, families)
    print(
        f"  All 13 features     F1={baseline_metrics['f1']:.3f}  RetroTP={baseline_metrics['retro_tp']}/12"
    )

    for i, fname in enumerate(feature_names):
        X_subset = np.delete(X, i, axis=1)
        preds, scores = lofo_cv(
            X_subset,
            y,
            families,
            SVC,
            {
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
                "probability": True,
                "random_state": 42,
            },
        )
        metrics = evaluate(y, preds, families)
        delta = metrics["f1"] - baseline_metrics["f1"]
        print(
            f"  Without {fname[:25]:25s} F1={metrics['f1']:.3f} ({delta:+.3f})  RetroTP={metrics['retro_tp']}/12"
        )

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY - Top 5 Configurations")
    print("=" * 70)
    sorted_results = sorted(results, key=lambda x: x["f1"], reverse=True)[:5]
    for i, r in enumerate(sorted_results, 1):
        print(
            f"{i}. {r['config']:40s} F1={r['f1']:.3f}  RetroTP={r['retro_tp']}/12  FP={r['retro_fp']}"
        )

    print(f"\nBest overall: {best_config} with F1={best_f1:.3f}")

    # Save best submission
    submission_df = pd.DataFrame(
        {
            "rt_name": rt_names,
            "predicted_active": best_predictions.astype(int),
            "predicted_score": best_scores,
        }
    )
    submission_df.to_csv("submissions/hp3_best.csv", index=False)
    print(f"\nSubmission saved: submissions/hp3_best.csv")


if __name__ == "__main__":
    main()
