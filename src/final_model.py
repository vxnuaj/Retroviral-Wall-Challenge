import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_curve


def load_data():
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


def lofo_cv(X, y, families, C=1.0, gamma="scale"):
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

        model = SVC(C=C, gamma=gamma, probability=True, random_state=42)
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
    f1 = f1_score(y_true, predictions)
    retro_mask = families == "Retroviral"
    retro_tp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 1))
    retro_fp = np.sum((predictions[retro_mask] == 1) & (y_true[retro_mask] == 0))
    return f1, retro_tp, retro_fp


def main():
    X, y, families, rt_names, feature_cols = load_data()

    predictions, scores = lofo_cv(X, y, families, C=1.0, gamma="scale")
    f1, retro_tp, retro_fp = evaluate(y, predictions, families)

    print(f"LOFO-CV Results:")
    print(f"  F1: {f1:.3f}")
    print(f"  Retroviral TP: {retro_tp}/12")
    print(f"  Retroviral FP: {retro_fp}")

    submission_df = pd.DataFrame(
        {
            "rt_name": rt_names,
            "predicted_active": predictions.astype(int),
            "predicted_score": scores,
        }
    )

    submission_df.to_csv("submissions/hp2_submission.csv", index=False)
    print(f"\nSubmission saved: submissions/hp2_submission.csv")


if __name__ == "__main__":
    main()
