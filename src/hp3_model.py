import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_curve


def load_data():
    """Load data with extended feature set."""
    sequences_df = pd.read_csv("data/rt_sequences.csv")
    features_df = pd.read_csv("data/handcrafted_features.csv")
    features_df = (
        features_df.set_index("rt_name").reindex(sequences_df["rt_name"]).reset_index()
    )

    # Original 13 contact features
    contact_cols = [
        c
        for c in features_df.columns
        if "hbond" in c.lower() or "hydrophobic" in c.lower()
    ]

    # Additional structural quality features to help distinguish FPs
    additional_cols = [
        "clash_binary",  # Structural clashes (0=no, 1=yes)
        "triad_best_rmsd",  # Catalytic triad geometry quality
        "ramachandran_outliers",  # Backbone conformation outliers
        "has_dgr_motif",  # DGR motif presence
    ]

    # Filter to columns that exist in the data
    available_additional = [c for c in additional_cols if c in features_df.columns]

    feature_cols = contact_cols + available_additional
    print(
        f"Using {len(contact_cols)} contact features + {len(available_additional)} structural features = {len(feature_cols)} total"
    )
    print(f"Additional features: {available_additional}")

    X = features_df[feature_cols].values
    y = sequences_df["active"].values
    families = sequences_df["rt_family"].values
    rt_names = sequences_df["rt_name"].values

    return X, y, families, rt_names, feature_cols


def lofo_cv(X, y, families, C=1.0, gamma="scale", class_weight=None):
    """Leave-one-family-out cross-validation."""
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

        model = SVC(
            C=C,
            gamma=gamma,
            probability=True,
            random_state=42,
            class_weight=class_weight,
        )
        model.fit(X_train, y_train)

        scores = model.predict_proba(X_test)[:, 1]
        train_scores = model.predict_proba(X_train)[:, 1]

        # Optimize threshold on training set
        precisions, recalls, thresholds = precision_recall_curve(y_train, train_scores)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = (
            thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
        )

        preds = (scores >= optimal_threshold).astype(int)
        all_predictions[test_mask] = preds
        all_scores[test_mask] = scores

    return all_predictions, all_scores


def evaluate(y_true, predictions, families):
    """Evaluate performance."""
    f1 = f1_score(y_true, predictions)

    # Retroviral metrics
    retro_mask = families == "Retroviral"
    retro_tp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 1))
    retro_fp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 0))
    retro_fn = np.sum((predictions[retro_mask] == 0) & (y_true[retro_mask] == 1))
    retro_tn = np.sum((predictions[retro_mask] == 0) & (y_true[retro_mask] == 0))

    # Overall TP/FP/FN/TN
    tp = np.sum((predictions == 1) & (y_true == 1))
    fp = np.sum((predictions == 1) & (y_true == 0))
    fn = np.sum((predictions == 0) & (y_true == 1))
    tn = np.sum((predictions == 0) & (y_true == 0))

    return {
        "f1": f1,
        "retro_tp": retro_tp,
        "retro_fp": retro_fp,
        "retro_fn": retro_fn,
        "retro_tn": retro_tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def main():
    X, y, families, rt_names, feature_cols = load_data()

    print("=" * 60)
    print("HP3: Enhanced Feature Engineering")
    print("=" * 60)

    # Test different configurations
    configs = [
        {
            "name": "HP2 Baseline (contact only)",
            "features": list(range(13)),
            "class_weight": None,
        },
        {
            "name": "All 17 features",
            "features": list(range(X.shape[1])),
            "class_weight": None,
        },
        {
            "name": "All 17 features + balanced",
            "features": list(range(X.shape[1])),
            "class_weight": "balanced",
        },
        {
            "name": "All 17 features + FP penalty (1.5x)",
            "features": list(range(X.shape[1])),
            "class_weight": {0: 1.5, 1: 1},
        },
        {
            "name": "All 17 features + FP penalty (2x)",
            "features": list(range(X.shape[1])),
            "class_weight": {0: 2, 1: 1},
        },
    ]

    results = []
    best_f1 = 0
    best_config = None
    best_predictions = None
    best_scores = None

    for config in configs:
        print(f"\n--- {config['name']} ---")
        X_subset = X[:, config["features"]]

        predictions, scores = lofo_cv(
            X_subset,
            y,
            families,
            C=1.0,
            gamma="scale",
            class_weight=config["class_weight"],
        )

        metrics = evaluate(y, predictions, families)

        print(f"  F1: {metrics['f1']:.3f}")
        print(
            f"  Retroviral: TP={metrics['retro_tp']}/12, FP={metrics['retro_fp']}, FN={metrics['retro_fn']}"
        )
        print(
            f"  Overall: TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}, TN={metrics['tn']}"
        )

        results.append(
            {
                "config": config["name"],
                "f1": metrics["f1"],
                "retro_tp": metrics["retro_tp"],
                "retro_fp": metrics["retro_fp"],
            }
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_config = config["name"]
            best_predictions = predictions
            best_scores = scores

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for r in results:
        print(
            f"{r['config']:35s} F1={r['f1']:.3f}  RetroTP={r['retro_tp']}/12  RetroFP={r['retro_fp']}"
        )

    print(f"\nBest configuration: {best_config}")
    print(f"Best F1: {best_f1:.3f}")

    # Save best submission
    submission_df = pd.DataFrame(
        {
            "rt_name": rt_names,
            "predicted_active": best_predictions.astype(int),
            "predicted_score": best_scores,
        }
    )

    submission_df.to_csv("submissions/hp3_submission.csv", index=False)
    print(f"\nSubmission saved: submissions/hp3_submission.csv")


if __name__ == "__main__":
    main()
