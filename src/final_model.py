"""
Retroviral Wall Challenge - Final Model
Contact Features + Ridge Regression with Proper LOFO-CV
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, precision_recall_curve
from scipy.stats import pearsonr


def load_data():
    sequences_df = pd.read_csv("data/rt_sequences.csv")
    features_df = pd.read_csv("data/handcrafted_features.csv")
    features_df = (
        features_df.set_index("rt_name").reindex(sequences_df["rt_name"]).reset_index()
    )

    X = features_df.select_dtypes(include=[np.number]).fillna(
        features_df.select_dtypes(include=[np.number]).median()
    )
    y = sequences_df["active"].values
    families = sequences_df["rt_family"].values
    rt_names = sequences_df["rt_name"].values

    return X, y, families, rt_names


def get_contact_features(X):
    return [c for c in X.columns if "hbond" in c.lower() or "hydrophobic" in c.lower()]


def lofo_cv(X_df, y, families, feature_cols, alpha=0.1):
    unique_families = np.unique(families)
    all_predictions = np.zeros(len(y))
    all_scores = np.zeros(len(y))

    for family in unique_families:
        test_mask = families == family
        train_mask = ~test_mask

        if len(np.unique(y[train_mask])) < 2:
            continue

        X_train = X_df.loc[train_mask, feature_cols].values
        X_test = X_df.loc[test_mask, feature_cols].values
        y_train = y[train_mask]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = Ridge(alpha=alpha)
        model.fit(X_train_scaled, y_train)

        scores = model.predict(X_test_scaled)
        train_scores = model.predict(X_train_scaled)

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
    f1 = f1_score(y_true, predictions)
    retro_mask = families == "Retroviral"
    retro_tp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 1))
    retro_fp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 0))
    return f1, retro_tp, retro_fp


def generate_submission(X_df, y, families, feature_cols, alpha=0.1):
    X_all = X_df[feature_cols].values
    scaler = StandardScaler()
    X_all_scaled = scaler.fit_transform(X_all)

    model = Ridge(alpha=alpha)
    model.fit(X_all_scaled, y)
    scores = model.predict(X_all_scaled)

    precisions, recalls, thresholds = precision_recall_curve(y, scores)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = (
        thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    )

    predictions = (scores >= optimal_threshold).astype(int)

    return predictions, scores, optimal_threshold


def main():
    X, y, families, rt_names = load_data()
    feature_cols = get_contact_features(X)

    print(f"Features: {len(feature_cols)}")
    print(f"Samples: {len(y)}")

    predictions, scores = lofo_cv(X, y, families, feature_cols, alpha=0.1)
    f1, retro_tp, retro_fp = evaluate(y, predictions, families)

    print(f"\nLOFO-CV Results:")
    print(f"  F1: {f1:.3f}")
    print(f"  Retroviral TP: {retro_tp}/12")
    print(f"  Retroviral FP: {retro_fp}")

    final_preds, final_scores, threshold = generate_submission(
        X, y, families, feature_cols, alpha=0.1
    )

    submission_df = pd.DataFrame(
        {
            "rt_name": rt_names,
            "predicted_active": final_preds,
            "predicted_score": final_scores,
        }
    )

    submission_df.to_csv("submissions/final_submission.csv", index=False)
    print(f"\nSubmission saved: submissions/final_submission.csv")
    print(f"  Threshold: {threshold:.3f}")
    print(f"  Predicted active: {final_preds.sum()}")


if __name__ == "__main__":
    main()
