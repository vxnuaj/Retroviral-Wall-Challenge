"""
HP2 Final: SVM RBF with Contact Features
Best performing model from hp2 exploration
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_curve


def lofo_cv_svm(X, y, families, C=1.0, gamma="scale"):
    """LOFO-CV with SVM RBF"""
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

        # Impute and scale
        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # SVM RBF
        model = SVC(C=C, gamma=gamma, probability=True, random_state=42)
        model.fit(X_train, y_train)

        scores = model.predict_proba(X_test)[:, 1]
        train_scores = model.predict_proba(X_train)[:, 1]

        # Optimize threshold
        precisions, recalls, thresholds = precision_recall_curve(y_train, train_scores)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = (
            thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
        )

        preds = (scores >= optimal_threshold).astype(int)
        all_predictions[test_mask] = preds
        all_scores[test_mask] = scores

    f1 = f1_score(y, all_predictions)
    retro_mask = families == "Retroviral"
    retro_tp = np.sum((all_predictions[retro_mask] == 1) & (y[retro_mask] == 1))
    retro_fp = np.sum((all_predictions[retro_mask] == 1) & (y[retro_mask] == 0))

    return f1, retro_tp, retro_fp, all_predictions, all_scores


def main():
    print("=" * 60)
    print("HP2 Final: SVM RBF with Contact Features")
    print("=" * 60)

    # Load data
    sequences_df = pd.read_csv("data/rt_sequences.csv")
    features_df = pd.read_csv("data/handcrafted_features.csv")
    features_df = (
        features_df.set_index("rt_name").reindex(sequences_df["rt_name"]).reset_index()
    )

    y = sequences_df["active"].values
    families = sequences_df["rt_family"].values

    # Contact features
    contact_cols = [
        c
        for c in features_df.columns
        if "hbond" in c.lower() or "hydrophobic" in c.lower()
    ]

    print(f"\nFeatures: {len(contact_cols)} contact features")
    X = features_df[contact_cols].values

    # Test different C values
    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING")
    print("=" * 60)

    best_f1 = 0
    best_params = {}

    for C in [0.1, 1.0, 10.0]:
        for gamma in ["scale", "auto", 0.01, 0.1]:
            f1, retro_tp, retro_fp, _, _ = lofo_cv_svm(X, y, families, C=C, gamma=gamma)
            print(
                f"C={C:4.1f}, gamma={str(gamma):6s} -> F1={f1:.3f}, Retro={retro_tp}/12 (FP={retro_fp})"
            )

            if f1 > best_f1:
                best_f1 = f1
                best_params = {
                    "C": C,
                    "gamma": gamma,
                    "retro_tp": retro_tp,
                    "retro_fp": retro_fp,
                }

    print("\n" + "=" * 60)
    print("BEST RESULT")
    print("=" * 60)
    print(f"Parameters: C={best_params['C']}, gamma={best_params['gamma']}")
    print(f"LOFO F1: {best_f1:.3f}")
    print(f"Retroviral TP: {best_params['retro_tp']}/12")
    print(f"Retroviral FP: {best_params['retro_fp']}")

    # Final model with best params
    f1, retro_tp, retro_fp, preds, scores = lofo_cv_svm(
        X, y, families, C=best_params["C"], gamma=best_params["gamma"]
    )

    # Generate submission
    submission_df = pd.DataFrame(
        {
            "rt_name": sequences_df["rt_name"],
            "predicted_active": preds.astype(int),
            "predicted_score": scores,
        }
    )

    submission_df.to_csv("submissions/hp2_submission.csv", index=False)
    print(f"\nSubmission saved: submissions/hp2_submission.csv")

    # Comparison
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(f"{'Method':<25}{'F1':<12}{'Retro TP'}")
    print("-" * 60)
    print(f"{'HP1 (Ridge)':<25}{0.615:<12.3f}{'6/12'}")
    print(f"{'HP2 (SVM RBF)':<25}{best_f1:<12.3f}{best_params['retro_tp']}/12")
    print("-" * 60)

    if best_params["retro_tp"] > 6:
        improvement = best_params["retro_tp"] - 6
        print(f"\n✓ IMPROVEMENT: +{improvement} Retroviral TP!")
        print(f"✓ F1 improvement: +{best_f1 - 0.615:.3f}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
