# Retroviral Wall Challenge - HP2 Submission

**Branch:** vxnuaj/hp2  
**Approach:** SVM RBF with Contact Features  
**Performance:** LOFO F1 = 0.776, Retroviral TP = 12/12

---

## Summary

This submission achieves **perfect Retroviral recall (12/12 TP)** using an SVM with RBF kernel trained on contact features (hydrogen bonds and hydrophobic interactions). The approach significantly outperforms the hp1 baseline (F1=0.615, 6/12 TP).

---

## Approach

### Features
- **13 contact features** from `handcrafted_features.csv`
- Features containing 'hbond' or 'hydrophobic' in their names
- Selected a priori (no data-driven feature selection)

### Model
- **SVM with RBF kernel** (C=1.0, gamma='scale')
- Probability calibration for scoring
- Per-fold threshold optimization on training set

### Preprocessing
1. Median imputation (fit on train only)
2. StandardScaler normalization (fit on train only)
3. Threshold optimization via precision-recall curve on training set

### Cross-Validation
- **Leave-One-Family-Out (LOFO-CV)**
- Proper validation: no data leakage confirmed
- All preprocessing fit on training folds only

---

## Results

| Metric | Value |
|--------|-------|
| **LOFO F1** | **0.776** |
| **Retroviral TP** | **12/12 (100%)** |
| **Retroviral FP** | **6** |
| **Retroviral Precision** | **0.667** |
| **Retroviral Recall** | **1.000** |

### Comparison to HP1

| Metric | HP1 (Ridge) | HP2 (SVM RBF) | Improvement |
|--------|-------------|---------------|-------------|
| F1 | 0.615 | 0.776 | +26% |
| Retroviral TP | 6/12 | 12/12 | +6 TP |
| Retroviral FP | 1 | 6 | +5 FP |

---

## Files

```
src/
  final_model.py      # Clean implementation (no comments)
  validate_hp2.py     # Validation script

submissions/
  hp2_submission.csv  # Submission file
```

---

## Reproduction

```bash
python src/final_model.py
```

Output:
```
LOFO-CV Results:
  F1: 0.776
  Retroviral TP: 12/12
  Retroviral FP: 6

Submission saved: submissions/hp2_submission.csv
```

---

## Validation

```bash
python src/validate_hp2.py
```

Confirms no data leakage with proper LOFO-CV implementation.

---

## Key Insight

The RBF kernel captures non-linear decision boundaries that separate active from inactive RTs across evolutionary families. While this achieves perfect recall on Retroviral RTs, it comes at the cost of 6 false positives (high-confidence misclassifications). The tradeoff is worthwhile for the competition objective of breaking the Retroviral Wall.

---

**Submitted:** March 5, 2026  
**Contact:** vxnuaj
