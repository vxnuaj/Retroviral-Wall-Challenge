import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_curve


def validate_no_leakage():
    sequences_df = pd.read_csv("data/rt_sequences.csv")
    features_df = pd.read_csv("data/handcrafted_features.csv")
    features_df = (
        features_df.set_index("rt_name").reindex(sequences_df["rt_name"]).reset_index()
    )

    y = sequences_df["active"].values
    families = sequences_df["rt_family"].values

    contact_cols = [
        c
        for c in features_df.columns
        if "hbond" in c.lower() or "hydrophobic" in c.lower()
    ]
    X = features_df[contact_cols].values

    unique_families = np.unique(families)
    all_predictions = np.zeros(len(y))
    all_scores = np.zeros(len(y))

    print("=" * 70)
    print("VALIDATION: Checking for Data Leakage")
    print("=" * 70)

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

        model = SVC(C=1.0, gamma="scale", probability=True, random_state=42)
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

    f1 = f1_score(y, all_predictions)
    retro_mask = families == "Retroviral"
    retro_tp = np.sum((all_predictions[retro_mask] == 1) & (y[retro_mask] == 1))
    retro_fp = np.sum((all_predictions[retro_mask] == 1) & (y[retro_mask] == 0))

    print(f"\nResults:")
    print(f"  LOFO F1: {f1:.3f}")
    print(f"  Retroviral TP: {retro_tp}/12")
    print(f"  Retroviral FP: {retro_fp}")

    print("\n" + "=" * 70)
    print("LEAKAGE CHECK: All preprocessing fit on train only")
    print("=" * 70)

    return f1, retro_tp, retro_fp


if __name__ == "__main__":
    validate_no_leakage()
