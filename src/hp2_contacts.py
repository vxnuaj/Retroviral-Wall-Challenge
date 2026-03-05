"""
HP2: Contact Map Distance Features
Extract residue-residue contact patterns from PDB files
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, precision_recall_curve
from Bio.PDB import PDBParser
from scipy.spatial.distance import pdist, squareform
import warnings

warnings.filterwarnings("ignore")


def extract_contact_features(pdb_path, max_residues=200):
    """Extract contact-based features from PDB"""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("RT", pdb_path)
    model = structure[0]

    # Get CA coordinates
    ca_coords = []
    for residue in model.get_residues():
        if "CA" in residue:
            ca_coords.append(residue["CA"].get_coord())

    if len(ca_coords) < 10:
        return None

    coords = np.array(ca_coords[:max_residues])

    # Distance matrix
    dist_matrix = squareform(pdist(coords))

    # Contact features at different distance thresholds
    features = {}

    for threshold in [6, 8, 10, 12]:
        contacts = (dist_matrix < threshold) & (dist_matrix > 0)

        # Global features
        features[f"contact_count_{threshold}A"] = (
            contacts.sum() / 2
        )  # Divide by 2 (symmetric)
        features[f"contact_density_{threshold}A"] = contacts.sum() / (
            len(coords) * (len(coords) - 1)
        )

        # Local features (per-residue statistics)
        contact_counts = contacts.sum(axis=1)
        features[f"avg_contacts_{threshold}A"] = contact_counts.mean()
        features[f"std_contacts_{threshold}A"] = contact_counts.std()
        features[f"max_contacts_{threshold}A"] = contact_counts.max()

        # Distance distribution
        dists = dist_matrix[np.triu_indices_from(dist_matrix, k=1)]
        close_dists = dists[dists < threshold]
        if len(close_dists) > 0:
            features[f"mean_dist_{threshold}A"] = close_dists.mean()
            features[f"std_dist_{threshold}A"] = close_dists.std()
        else:
            features[f"mean_dist_{threshold}A"] = threshold
            features[f"std_dist_{threshold}A"] = 0

    # Chain shape features
    features["n_residues"] = len(coords)

    # Radius of gyration
    center = coords.mean(axis=0)
    rg = np.sqrt(np.mean(np.sum((coords - center) ** 2, axis=1)))
    features["radius_gyration"] = rg

    # End-to-end distance
    e2e = np.linalg.norm(coords[0] - coords[-1])
    features["end_to_end"] = e2e

    # Compactness
    features["compactness"] = features["n_residues"] / (rg**3 + 1e-6)

    return features


def build_contact_features(sequences_df):
    """Build feature matrix from contact patterns"""
    features_list = []

    for rt_name in sequences_df["rt_name"]:
        pdb_path = f"data/structures/{rt_name}.pdb"
        feats = extract_contact_features(pdb_path)

        if feats is None:
            feats = {}

        feats["rt_name"] = rt_name
        features_list.append(feats)

    df = pd.DataFrame(features_list)
    return df


def lofo_cv_contact(X_contact, X_handcrafted, y, families, mode="contact"):
    """LOFO-CV with contact features"""
    from sklearn.impute import SimpleImputer

    unique_families = np.unique(families)
    all_predictions = np.zeros(len(y))
    all_scores = np.zeros(len(y))

    for family in unique_families:
        test_mask = families == family
        train_mask = ~test_mask

        if len(np.unique(y[train_mask])) < 2:
            continue

        if mode == "contact":
            X_train = X_contact[train_mask]
            X_test = X_contact[test_mask]
        elif mode == "handcrafted":
            contact_cols = [
                c
                for c in X_handcrafted.columns
                if "hbond" in c.lower() or "hydrophobic" in c.lower()
            ]
            X_train = X_handcrafted.loc[train_mask, contact_cols].values
            X_test = X_handcrafted.loc[test_mask, contact_cols].values
        else:  # combined
            contact_cols = [
                c
                for c in X_handcrafted.columns
                if "hbond" in c.lower() or "hydrophobic" in c.lower()
            ]
            X_train_hc = X_handcrafted.loc[train_mask, contact_cols].values
            X_test_hc = X_handcrafted.loc[test_mask, contact_cols].values
            X_train = np.hstack([X_contact[train_mask], X_train_hc])
            X_test = np.hstack([X_contact[test_mask], X_test_hc])

        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = Ridge(alpha=0.1)
        model.fit(X_train, y[train_mask])

        scores = model.predict(X_test)
        train_scores = model.predict(X_train)

        precisions, recalls, thresholds = precision_recall_curve(
            y[train_mask], train_scores
        )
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
    print("HP2: Contact Map Features")
    print("=" * 60)

    sequences_df = pd.read_csv("data/rt_sequences.csv")
    features_df = pd.read_csv("data/handcrafted_features.csv")
    features_df = (
        features_df.set_index("rt_name").reindex(sequences_df["rt_name"]).reset_index()
    )

    y = sequences_df["active"].values
    families = sequences_df["rt_family"].values

    print("\nExtracting contact map features from PDBs...")
    contact_df = build_contact_features(sequences_df)

    # Get numeric columns
    feature_cols = [c for c in contact_df.columns if c != "rt_name"]
    X_contact = (
        contact_df[feature_cols].fillna(contact_df[feature_cols].median()).values
    )

    print(f"Extracted {len(feature_cols)} contact features")

    print("\n" + "=" * 60)
    print("TESTING")
    print("=" * 60)

    print("\n1. Contact map features:")
    f1_c, retro_c = lofo_cv_contact(X_contact, features_df, y, families, "contact")
    print(f"   F1: {f1_c:.3f}, Retroviral TP: {retro_c}/12")

    print("\n2. Handcrafted contact (hp1 baseline):")
    f1_h, retro_h = lofo_cv_contact(X_contact, features_df, y, families, "handcrafted")
    print(f"   F1: {f1_h:.3f}, Retroviral TP: {retro_h}/12")

    print("\n3. Combined:")
    f1_comb, retro_comb = lofo_cv_contact(
        X_contact, features_df, y, families, "combined"
    )
    print(f"   F1: {f1_comb:.3f}, Retroviral TP: {retro_comb}/12")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Approach':<30}{'F1':<12}{'Retro TP'}")
    print("-" * 60)
    print(f"{'Contact map':<30}{f1_c:<12.3f}{retro_c}/12")
    print(f"{'Handcrafted (hp1)':<30}{f1_h:<12.3f}{retro_h}/12")
    print(f"{'Combined':<30}{f1_comb:<12.3f}{retro_comb}/12")
    print("-" * 60)

    best_f1 = max(f1_c, f1_h, f1_comb)
    best_retro = max(retro_c, retro_h, retro_comb)
    print(f"\nBest: F1={best_f1:.3f}, Retroviral={best_retro}/12")

    if best_retro > 6:
        print("✓ IMPROVEMENT!")
    elif best_retro == 6:
        print("~ Matches hp1")
    else:
        print("~ Below hp1 (6/12)")


if __name__ == "__main__":
    main()
