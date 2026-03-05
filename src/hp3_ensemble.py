import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_curve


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


def lofo_cv_ensemble(X, y, families):
    """
    Ensemble: RBF SVM + Linear SVM
    Predict active only if BOTH models agree (both predict 1)
    """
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

        # Train RBF SVM
        rbf_model = SVC(
            kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42
        )
        rbf_model.fit(X_train, y_train)
        rbf_scores = rbf_model.predict_proba(X_test)[:, 1]
        rbf_train_scores = rbf_model.predict_proba(X_train)[:, 1]

        # Train Linear SVM
        linear_model = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
        linear_model.fit(X_train, y_train)
        linear_scores = linear_model.predict_proba(X_test)[:, 1]
        linear_train_scores = linear_model.predict_proba(X_train)[:, 1]

        # Optimize thresholds separately
        # RBF threshold
        precisions_rbf, recalls_rbf, thresholds_rbf = precision_recall_curve(
            y_train, rbf_train_scores
        )
        f1_scores_rbf = (
            2 * (precisions_rbf * recalls_rbf) / (precisions_rbf + recalls_rbf + 1e-10)
        )
        optimal_idx_rbf = np.argmax(f1_scores_rbf)
        threshold_rbf = (
            thresholds_rbf[optimal_idx_rbf]
            if optimal_idx_rbf < len(thresholds_rbf)
            else 0.5
        )

        # Linear threshold
        precisions_lin, recalls_lin, thresholds_lin = precision_recall_curve(
            y_train, linear_train_scores
        )
        f1_scores_lin = (
            2 * (precisions_lin * recalls_lin) / (precisions_lin + recalls_lin + 1e-10)
        )
        optimal_idx_lin = np.argmax(f1_scores_lin)
        threshold_lin = (
            thresholds_lin[optimal_idx_lin]
            if optimal_idx_lin < len(thresholds_lin)
            else 0.5
        )

        # Predictions from each model
        rbf_preds = (rbf_scores >= threshold_rbf).astype(int)
        linear_preds = (linear_scores >= threshold_lin).astype(int)

        # ENSEMBLE: Active only if BOTH predict 1
        ensemble_preds = (rbf_preds == 1) & (linear_preds == 1)

        # Score: average of both models
        ensemble_scores = (rbf_scores + linear_scores) / 2

        all_predictions[test_mask] = ensemble_preds.astype(int)
        all_scores[test_mask] = ensemble_scores

    return all_predictions, all_scores


def lofo_cv_or_ensemble(X, y, families):
    """
    Alternative ensemble: Predict active if EITHER model predicts 1 (more recall)
    """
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

        # Train both models
        rbf_model = SVC(
            kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42
        )
        rbf_model.fit(X_train, y_train)
        rbf_scores = rbf_model.predict_proba(X_test)[:, 1]

        linear_model = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
        linear_model.fit(X_train, y_train)
        linear_scores = linear_model.predict_proba(X_test)[:, 1]

        # OR ensemble: predict 1 if either model predicts 1
        rbf_preds = (rbf_scores >= 0.5).astype(int)
        linear_preds = (linear_scores >= 0.5).astype(int)
        ensemble_preds = (rbf_preds == 1) | (linear_preds == 1)

        ensemble_scores = (rbf_scores + linear_scores) / 2

        all_predictions[test_mask] = ensemble_preds.astype(int)
        all_scores[test_mask] = ensemble_scores

    return all_predictions, all_scores


def lofo_cv_weighted_score(X, y, families, rbf_weight=0.7):
    """
    Weighted score ensemble: combine scores with RBF weighted more heavily
    """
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

        # Train both models
        rbf_model = SVC(
            kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42
        )
        rbf_model.fit(X_train, y_train)
        rbf_scores = rbf_model.predict_proba(X_train)[:, 1]
        rbf_test_scores = rbf_model.predict_proba(X_test)[:, 1]

        linear_model = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
        linear_model.fit(X_train, y_train)
        linear_scores = linear_model.predict_proba(X_train)[:, 1]
        linear_test_scores = linear_model.predict_proba(X_test)[:, 1]

        # Weighted combination
        train_combined = rbf_weight * rbf_scores + (1 - rbf_weight) * linear_scores
        test_combined = (
            rbf_weight * rbf_test_scores + (1 - rbf_weight) * linear_test_scores
        )

        # Optimize threshold on combined score
        precisions, recalls, thresholds = precision_recall_curve(
            y_train, train_combined
        )
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = (
            thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
        )

        preds = (test_combined >= optimal_threshold).astype(int)
        all_predictions[test_mask] = preds
        all_scores[test_mask] = test_combined

    return all_predictions, all_scores


def evaluate(y_true, predictions, families):
    f1 = f1_score(y_true, predictions)
    retro_mask = families == "Retroviral"
    retro_tp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 1))
    retro_fp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 0))
    retro_fn = np.sum((predictions[retro_mask] == 0) & (y_true[retro_mask] == 1))
    tp = np.sum((predictions == 1) & (y_true == 1))
    fp = np.sum((predictions == 1) & (y_true == 0))
    fn = np.sum((predictions == 0) & (y_true == 1))
    tn = np.sum((predictions == 0) & (y_true == 0))
    return {
        "f1": f1,
        "retro_tp": retro_tp,
        "retro_fp": retro_fp,
        "retro_fn": retro_fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def main():
    X, y, families, rt_names, feature_names = load_data()

    print("=" * 70)
    print("HP3: Ensemble Methods (RBF + Linear SVM)")
    print("=" * 70)

    results = []
    best_f1 = 0
    best_config = None
    best_predictions = None
    best_scores = None

    # 1. Baseline RBF
    print("\n--- Baseline ---")
    unique_families = np.unique(families)
    rbf_preds = np.zeros(len(y))
    rbf_scores = np.zeros(len(y))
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
            kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42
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
        rbf_preds[test_mask] = preds
        rbf_scores[test_mask] = scores

    metrics = evaluate(y, rbf_preds, families)
    print(
        f"  RBF alone          F1={metrics['f1']:.3f}  RetroTP={metrics['retro_tp']}/12  FP={metrics['retro_fp']}"
    )
    results.append(
        {
            "config": "RBF alone",
            "f1": metrics["f1"],
            "retro_tp": metrics["retro_tp"],
            "retro_fp": metrics["retro_fp"],
        }
    )
    if metrics["f1"] > best_f1:
        best_f1 = metrics["f1"]
        best_config = "RBF alone"
        best_predictions = rbf_preds
        best_scores = rbf_scores

    # 2. AND ensemble (both must agree)
    print("\n--- Ensemble: AND (both predict active) ---")
    preds, scores = lofo_cv_ensemble(X, y, families)
    metrics = evaluate(y, preds, families)
    print(
        f"  RBF AND Linear     F1={metrics['f1']:.3f}  RetroTP={metrics['retro_tp']}/12  FP={metrics['retro_fp']}  FN={metrics['retro_fn']}"
    )
    results.append(
        {
            "config": "RBF AND Linear",
            "f1": metrics["f1"],
            "retro_tp": metrics["retro_tp"],
            "retro_fp": metrics["retro_fp"],
        }
    )
    if metrics["f1"] > best_f1:
        best_f1 = metrics["f1"]
        best_config = "RBF AND Linear"
        best_predictions = preds
        best_scores = scores

    # 3. OR ensemble (either predicts active)
    print("\n--- Ensemble: OR (either predicts active) ---")
    preds, scores = lofo_cv_or_ensemble(X, y, families)
    metrics = evaluate(y, preds, families)
    print(
        f"  RBF OR Linear      F1={metrics['f1']:.3f}  RetroTP={metrics['retro_tp']}/12  FP={metrics['retro_fp']}"
    )
    results.append(
        {
            "config": "RBF OR Linear",
            "f1": metrics["f1"],
            "retro_tp": metrics["retro_tp"],
            "retro_fp": metrics["retro_fp"],
        }
    )
    if metrics["f1"] > best_f1:
        best_f1 = metrics["f1"]
        best_config = "RBF OR Linear"
        best_predictions = preds
        best_scores = scores

    # 4. Weighted score ensembles
    print("\n--- Ensemble: Weighted Score Combination ---")
    for rbf_w in [0.5, 0.6, 0.7, 0.8, 0.9]:
        preds, scores = lofo_cv_weighted_score(X, y, families, rbf_weight=rbf_w)
        metrics = evaluate(y, preds, families)
        print(
            f"  RBF weight {rbf_w:.1f}       F1={metrics['f1']:.3f}  RetroTP={metrics['retro_tp']}/12  FP={metrics['retro_fp']}"
        )
        results.append(
            {
                "config": f"Weighted RBF={rbf_w}",
                "f1": metrics["f1"],
                "retro_tp": metrics["retro_tp"],
                "retro_fp": metrics["retro_fp"],
            }
        )
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_config = f"Weighted RBF={rbf_w}"
            best_predictions = preds
            best_scores = scores

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY - All Configurations")
    print("=" * 70)
    sorted_results = sorted(results, key=lambda x: x["f1"], reverse=True)
    for i, r in enumerate(sorted_results, 1):
        marker = " <-- BEST" if r["config"] == best_config else ""
        print(
            f"{i}. {r['config']:25s} F1={r['f1']:.3f}  RetroTP={r['retro_tp']}/12  FP={r['retro_fp']}{marker}"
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
    submission_df.to_csv("submissions/hp3_ensemble.csv", index=False)
    print(f"\nSubmission saved: submissions/hp3_ensemble.csv")


if __name__ == "__main__":
    main()
