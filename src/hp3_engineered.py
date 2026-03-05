import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_curve


def load_data_with_engineered_features():
    """Load data with engineered feature combinations."""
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

    print(f"Original contact features: {len(contact_cols)}")

    # Get base feature values
    X_base = features_df[contact_cols].values

    # Create engineered features
    engineered_list = []

    # 1. Ratios (pocket vs whole)
    pocket_hbond_ratio = features_df["pocket_hbonds"].values / (
        features_df["n_hbonds"].values + 1e-10
    )
    pocket_hydrophobic_ratio = features_df["pocket_hydrophobic"].values / (
        features_df["n_hydrophobic_contacts"].values + 1e-10
    )
    engineered_list.append(pocket_hbond_ratio)
    engineered_list.append(pocket_hydrophobic_ratio)
    print("Added: pocket_hbond_ratio, pocket_hydrophobic_ratio")

    # 2. Per-residue differences (pocket vs whole)
    hbond_efficiency_diff = (
        features_df["pocket_hbonds_per_res"].values
        - features_df["hbonds_per_res"].values
    )
    hydrophobic_efficiency_diff = (
        features_df["pocket_hydrophobic_per_res"].values
        - features_df["hydrophobic_per_res"].values
    )
    engineered_list.append(hbond_efficiency_diff)
    engineered_list.append(hydrophobic_efficiency_diff)
    print("Added: hbond_efficiency_diff, hydrophobic_efficiency_diff")

    # 3. Interactions (multiplicative)
    hbond_hydrophobic_interaction = (
        features_df["n_hbonds"].values * features_df["n_hydrophobic_contacts"].values
    )
    per_res_interaction = (
        features_df["hbonds_per_res"].values * features_df["hydrophobic_per_res"].values
    )
    engineered_list.append(hbond_hydrophobic_interaction)
    engineered_list.append(per_res_interaction)
    print("Added: hbond_hydrophobic_interaction, per_res_interaction")

    # 4. Total contacts
    total_contacts = (
        features_df["n_hbonds"].values + features_df["n_hydrophobic_contacts"].values
    )
    total_pocket_contacts = (
        features_df["pocket_hbonds"].values + features_df["pocket_hydrophobic"].values
    )
    engineered_list.append(total_contacts)
    engineered_list.append(total_pocket_contacts)
    print("Added: total_contacts, total_pocket_contacts")

    # Stack all features
    X_engineered = np.column_stack(engineered_list)
    X = np.hstack([X_base, X_engineered])

    feature_names = contact_cols + [
        "pocket_hbond_ratio",
        "pocket_hydrophobic_ratio",
        "hbond_efficiency_diff",
        "hydrophobic_efficiency_diff",
        "hbond_hydrophobic_interaction",
        "per_res_interaction",
        "total_contacts",
        "total_pocket_contacts",
    ]

    y = sequences_df["active"].values
    families = sequences_df["rt_family"].values
    rt_names = sequences_df["rt_name"].values

    return X, y, families, rt_names, feature_names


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
    X, y, families, rt_names, feature_names = load_data_with_engineered_features()

    print(f"\nTotal features: {X.shape[1]}")
    print("=" * 60)
    print("HP3: Engineered Feature Combinations")
    print("=" * 60)

    # Test configurations
    configs = [
        {
            "name": "Original 13 features",
            "feature_indices": list(range(13)),
            "class_weight": None,
        },
        {
            "name": "13 + 8 engineered (21 total)",
            "feature_indices": list(range(21)),
            "class_weight": None,
        },
        {
            "name": "8 engineered only",
            "feature_indices": list(range(13, 21)),
            "class_weight": None,
        },
        {
            "name": "21 features + FP penalty (1.5x)",
            "feature_indices": list(range(21)),
            "class_weight": {0: 1.5, 1: 1},
        },
    ]

    results = []
    best_f1 = 0
    best_config = None
    best_predictions = None
    best_scores = None

    for config in configs:
        print(f"\n--- {config['name']} ---")
        X_subset = X[:, config["feature_indices"]]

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
        print(f"  Retroviral: TP={metrics['retro_tp']}/12, FP={metrics['retro_fp']}")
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
            f"{r['config']:40s} F1={r['f1']:.3f}  RetroTP={r['retro_tp']}/12  RetroFP={r['retro_fp']}"
        )

    print(f"\nBest configuration: {best_config}")
    print(f"Best F1: {best_f1:.3f}")

    # Save submission
    submission_df = pd.DataFrame(
        {
            "rt_name": rt_names,
            "predicted_active": best_predictions.astype(int),
            "predicted_score": best_scores,
        }
    )

    submission_df.to_csv("submissions/hp3_engineered.csv", index=False)
    print(f"\nSubmission saved: submissions/hp3_engineered.csv")


if __name__ == "__main__":
    main()
