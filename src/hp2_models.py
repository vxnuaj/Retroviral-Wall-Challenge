"""
HP2: Ensemble Methods with Contact Features
Try different models to improve on hp1 baseline
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score, precision_recall_curve
import warnings

warnings.filterwarnings("ignore")


def lofo_cv_model(X_df, y, families, feature_cols, model_type="ridge", **model_params):
    """LOFO-CV with specified model"""
    from sklearn.impute import SimpleImputer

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

        # Impute missing values
        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if model_type == "ridge":
            model = Ridge(alpha=model_params.get("alpha", 0.1))
            model.fit(X_train, y_train)
            scores = model.predict(X_test)
            train_scores = model.predict(X_train)
        elif model_type == "logreg":
            model = LogisticRegression(
                C=model_params.get("C", 0.01), max_iter=1000, random_state=42
            )
            model.fit(X_train, y_train)
            scores = model.predict_proba(X_test)[:, 1]
            train_scores = model.predict_proba(X_train)[:, 1]
        elif model_type == "rf":
            model = RandomForestClassifier(
                n_estimators=model_params.get("n_estimators", 100),
                max_depth=model_params.get("max_depth", 3),
                min_samples_leaf=model_params.get("min_samples_leaf", 2),
                random_state=42,
            )
            model.fit(X_train, y_train)
            scores = model.predict_proba(X_test)[:, 1]
            train_scores = model.predict_proba(X_train)[:, 1]
        elif model_type == "gb":
            model = GradientBoostingClassifier(
                n_estimators=model_params.get("n_estimators", 50),
                max_depth=model_params.get("max_depth", 2),
                learning_rate=model_params.get("learning_rate", 0.1),
                random_state=42,
            )
            model.fit(X_train, y_train)
            scores = model.predict_proba(X_test)[:, 1]
            train_scores = model.predict_proba(X_train)[:, 1]
        elif model_type == "svm":
            model = SVC(
                C=model_params.get("C", 1.0),
                kernel=model_params.get("kernel", "rbf"),
                gamma=model_params.get("gamma", "scale"),
                probability=True,
                random_state=42,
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

    f1 = f1_score(y, all_predictions)
    retro_mask = families == "Retroviral"
    retro_tp = np.sum((all_predictions[retro_mask] == 1) & (y[retro_mask] == 1))

    return f1, retro_tp


def main():
    print("=" * 60)
    print("HP2: Model Comparison")
    print("=" * 60)

    sequences_df = pd.read_csv("data/rt_sequences.csv")
    features_df = pd.read_csv("data/handcrafted_features.csv")
    features_df = (
        features_df.set_index("rt_name").reindex(sequences_df["rt_name"]).reset_index()
    )

    y = sequences_df["active"].values
    families = sequences_df["rt_family"].values

    # Contact features (from hp1)
    contact_cols = [
        c
        for c in features_df.columns
        if "hbond" in c.lower() or "hydrophobic" in c.lower()
    ]

    print(f"\nTesting {len(contact_cols)} contact features with different models...")
    print(f"Features: {contact_cols}")

    results = []

    # 1. Ridge (hp1 baseline)
    print("\n1. Ridge Regression (alpha=0.1):")
    f1, retro = lofo_cv_model(
        features_df, y, families, contact_cols, "ridge", alpha=0.1
    )
    print(f"   F1: {f1:.3f}, Retroviral TP: {retro}/12")
    results.append(("Ridge (α=0.1)", f1, retro))

    # 2. Ridge with different alpha
    print("\n2. Ridge Regression (alpha=1.0):")
    f1, retro = lofo_cv_model(
        features_df, y, families, contact_cols, "ridge", alpha=1.0
    )
    print(f"   F1: {f1:.3f}, Retroviral TP: {retro}/12")
    results.append(("Ridge (α=1.0)", f1, retro))

    # 3. Logistic Regression
    print("\n3. Logistic Regression (C=0.01):")
    f1, retro = lofo_cv_model(features_df, y, families, contact_cols, "logreg", C=0.01)
    print(f"   F1: {f1:.3f}, Retroviral TP: {retro}/12")
    results.append(("LogReg (C=0.01)", f1, retro))

    # 4. Random Forest
    print("\n4. Random Forest (depth=3):")
    f1, retro = lofo_cv_model(
        features_df, y, families, contact_cols, "rf", max_depth=3, min_samples_leaf=2
    )
    print(f"   F1: {f1:.3f}, Retroviral TP: {retro}/12")
    results.append(("RF (d=3)", f1, retro))

    # 5. Random Forest with different depth
    print("\n5. Random Forest (depth=5):")
    f1, retro = lofo_cv_model(
        features_df, y, families, contact_cols, "rf", max_depth=5, min_samples_leaf=2
    )
    print(f"   F1: {f1:.3f}, Retroviral TP: {retro}/12")
    results.append(("RF (d=5)", f1, retro))

    # 6. Gradient Boosting
    print("\n6. Gradient Boosting (depth=2):")
    f1, retro = lofo_cv_model(
        features_df, y, families, contact_cols, "gb", max_depth=2, n_estimators=50
    )
    print(f"   F1: {f1:.3f}, Retroviral TP: {retro}/12")
    results.append(("GB (d=2)", f1, retro))

    # 7. SVM RBF
    print("\n7. SVM RBF (C=1.0):")
    f1, retro = lofo_cv_model(
        features_df, y, families, contact_cols, "svm", C=1.0, kernel="rbf"
    )
    print(f"   F1: {f1:.3f}, Retroviral TP: {retro}/12")
    results.append(("SVM RBF", f1, retro))

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Model':<25}{'F1':<12}{'Retro TP'}")
    print("-" * 60)
    for name, f1, retro in results:
        print(f"{name:<25}{f1:<12.3f}{retro}/12")
    print("-" * 60)

    best_f1 = max([r[1] for r in results])
    best_retro = max([r[2] for r in results])
    print(f"\nBest: F1={best_f1:.3f}, Retroviral={best_retro}/12")

    if best_retro > 6:
        print("✓ IMPROVEMENT over hp1!")
    elif best_retro == 6:
        print("~ Matches hp1")
    else:
        print("~ Below hp1")


if __name__ == "__main__":
    main()
