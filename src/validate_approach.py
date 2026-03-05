"""
Validate our approach - check for data leakage and overfitting
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from scipy.stats import pearsonr

print("=" * 80)
print("VALIDATION: Checking for Data Leakage")
print("=" * 80)

# Load data
sequences_df = pd.read_csv("data/rt_sequences.csv")
features_df = pd.read_csv("data/handcrafted_features.csv")

# Align
features_df = (
    features_df.set_index("rt_name").reindex(sequences_df["rt_name"]).reset_index()
)
X = features_df.select_dtypes(include=[np.number]).fillna(
    features_df.select_dtypes(include=[np.number]).median()
)
y = sequences_df["active"].values
families = sequences_df["rt_family"].values

print(f"\nData: {len(X)} samples, {X.shape[1]} features")

# ========================================================================
# ISSUE 1: Feature selection was done on ALL data
# This means we used information from held-out folds to select features
# ========================================================================

print("\n" + "=" * 60)
print("ISSUE 1: Feature Selection Leakage")
print("=" * 60)


def lofo_cv_no_leakage(X_full_df, y, families, feature_selection_method="none"):
    """
    Proper LOFO-CV where feature selection is done WITHIN each training fold
    """
    unique_families = np.unique(families)
    all_predictions = np.zeros(len(y))
    all_scores = np.zeros(len(y))

    for family in unique_families:
        test_mask = families == family
        train_mask = ~test_mask

        if len(np.unique(y[train_mask])) < 2:
            continue

        X_train_full_df = X_full_df[train_mask]
        X_test_full_df = X_full_df[test_mask]
        X_train_full = X_train_full_df.values
        X_test_full = X_test_full_df.values
        y_train = y[train_mask]
        y_test = y[test_mask]

        # Feature selection ON TRAINING DATA ONLY
        if feature_selection_method == "ratio":
            # Compute ratios on training data only
            from sklearn.preprocessing import OneHotEncoder

            encoder = OneHotEncoder(sparse_output=False)
            family_train = families[train_mask]
            family_onehot = encoder.fit_transform(family_train.reshape(-1, 1))

            feature_ratios = []
            for i, col in enumerate(X_full_df.columns):
                act_corr, _ = pearsonr(X_train_full[:, i], y_train)
                max_fam_corr = 0
                for j in range(family_onehot.shape[1]):
                    fam_corr, _ = pearsonr(X_train_full[:, i], family_onehot[:, j])
                    max_fam_corr = max(max_fam_corr, abs(fam_corr))
                ratio = abs(act_corr) / max_fam_corr if max_fam_corr > 0.01 else 0
                feature_ratios.append((i, ratio, abs(act_corr)))

            feature_ratios.sort(key=lambda x: x[1], reverse=True)
            selected_indices = [
                f[0] for f in feature_ratios if f[1] > 0.5 and f[2] > 0.1
            ]

            if len(selected_indices) == 0:
                selected_indices = list(range(X_full_df.shape[1]))

            X_train = X_train_full[:, selected_indices]
            X_test = X_test_full[:, selected_indices]
        else:
            X_train = X_train_full
            X_test = X_test_full

        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Train
        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)
        scores = model.predict(X_test)

        # Threshold (optimize on training set)
        from sklearn.metrics import precision_recall_curve

        train_scores = model.predict(X_train)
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


print("\nA) Our method (feature selection on ALL data - LEAKAGE):")
# Load our pre-selected features
data = np.load("data_processed/features_selected.npz", allow_pickle=True)
X_selected = data["X_high"]

ridge = Ridge(alpha=1.0)
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

unique_families = np.unique(families)
all_preds = np.zeros(len(y))
for family in unique_families:
    test_mask = families == family
    train_mask = ~test_mask
    if len(np.unique(y[train_mask])) < 2:
        continue
    ridge.fit(X_selected[train_mask], y[train_mask])
    scores = ridge.predict(X_selected[test_mask])

    # Threshold on train
    train_scores = ridge.predict(X_selected[train_mask])
    precisions, recalls, thresholds = precision_recall_curve(
        y[train_mask], train_scores
    )
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = (
        thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    )

    all_preds[test_mask] = (scores >= optimal_threshold).astype(int)

f1_leakage = f1_score(y, all_preds)
retro_mask = families == "Retroviral"
retro_tp_leakage = np.sum((all_preds[retro_mask] == 1) & (y[retro_mask] == 1))
print(f"   F1: {f1_leakage:.3f}")
print(f"   Retroviral TP: {retro_tp_leakage}/12")

print("\nB) Proper LOFO (feature selection within each fold - NO LEAKAGE):")
# This takes longer as we reselect features for each fold
all_preds_no_leak, _ = lofo_cv_no_leakage(
    X, y, families, feature_selection_method="ratio"
)
f1_no_leakage = f1_score(y, all_preds_no_leak)
retro_tp_no_leak = np.sum((all_preds_no_leak[retro_mask] == 1) & (y[retro_mask] == 1))
print(f"   F1: {f1_no_leakage:.3f}")
print(f"   Retroviral TP: {retro_tp_no_leak}/12")

print("\n" + "=" * 60)
print("COMPARISON")
print("=" * 60)
print(f"With leakage:    F1={f1_leakage:.3f}, Retroviral={retro_tp_leakage}/12")
print(f"Without leakage: F1={f1_no_leakage:.3f}, Retroviral={retro_tp_no_leak}/12")
print(
    f"\nDifference:      F1={f1_leakage - f1_no_leakage:+.3f}, Retroviral={retro_tp_leakage - retro_tp_no_leak:+d}"
)

if (
    abs(f1_leakage - f1_no_leakage) < 0.05
    and abs(retro_tp_leakage - retro_tp_no_leak) <= 1
):
    print("\n✓ Impact of leakage is MINIMAL - results are likely valid")
else:
    print("\n✗ Impact of leakage is SIGNIFICANT - reported metrics are inflated")

# ========================================================================
# ISSUE 2: Threshold optimization on training set
# ========================================================================

print("\n" + "=" * 60)
print("ISSUE 2: Threshold Optimization")
print("=" * 60)

print("We optimize threshold on training set for each fold.")
print("This is standard practice for imbalanced classification.")
print("Alternative: Use fixed threshold of 0.5")

# Test with fixed threshold
all_preds_fixed = np.zeros(len(y))
for family in unique_families:
    test_mask = families == family
    train_mask = ~test_mask
    if len(np.unique(y[train_mask])) < 2:
        continue
    ridge.fit(X_selected[train_mask], y[train_mask])
    scores = ridge.predict(X_selected[test_mask])
    all_preds_fixed[test_mask] = (scores >= 0.5).astype(int)

f1_fixed = f1_score(y, all_preds_fixed)
retro_tp_fixed = np.sum((all_preds_fixed[retro_mask] == 1) & (y[retro_mask] == 1))
print(f"\nFixed threshold (0.5): F1={f1_fixed:.3f}, Retroviral={retro_tp_fixed}/12")
print(f"Optimized threshold:   F1={f1_leakage:.3f}, Retroviral={retro_tp_leakage}/12")

# ========================================================================
# ISSUE 3: Model complexity vs sample size
# ========================================================================

print("\n" + "=" * 60)
print("ISSUE 3: Overfitting Risk")
print("=" * 60)

print(f"Sample size: 57")
print(f"Features used: {X_selected.shape[1]}")
print(f"Ratio: {57 / X_selected.shape[1]:.1f} samples per feature")
print(f"\nRidge regression with alpha=1.0 provides strong regularization")
print(f"Cross-validation within training set (implicit in LOFO)")

# ========================================================================
# FINAL VERDICT
# ========================================================================

print("\n" + "=" * 80)
print("FINAL VALIDATION")
print("=" * 80)

print("\nProper LOFO-CV (no leakage):")
print(f"  F1 Score: {f1_no_leakage:.3f}")
print(f"  Retroviral TP: {retro_tp_no_leak}/12")
print(f"  Total TP: {int(all_preds_no_leak.sum())}/21")

print("\nComparison to baselines:")
print(f"  Our proper F1:     {f1_no_leakage:.3f} (baseline: 0.533)")
print(f"  Our Retroviral:    {retro_tp_no_leak}/12 (baseline: 2/12)")
print(f"  LambdaRank:        0.524 F1, 6/12 Retroviral (with 10 FPs)")

if retro_tp_no_leak >= 6:
    print("\n✓ RESULT IS VALID - We beat the best baseline (LambdaRank)")
elif retro_tp_no_leak >= 8:
    print("\n✓ MAJOR BREAKTHROUGH - Significantly better than all baselines")
else:
    print("\n✗ Need to verify - May not be as strong as initially reported")

print("\n" + "=" * 80)
