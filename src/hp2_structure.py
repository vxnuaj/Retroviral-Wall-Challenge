"""
HP2: Structure-Based Approach
Extract 3D structural features from PDB files
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, precision_recall_curve
from Bio.PDB import PDBParser, PPBuilder
from Bio.PDB.DSSP import DSSP
import warnings

warnings.filterwarnings("ignore")


def extract_pdb_features(pdb_path):
    """Extract structural features from a single PDB file"""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("RT", pdb_path)
    model = structure[0]

    features = {}

    # Basic structure stats
    residues = list(model.get_residues())
    features["n_residues"] = len(residues)

    # Secondary structure (if DSSP available)
    try:
        dssp = DSSP(model, pdb_path)
        ss_dict = dict(dssp)

        ss_types = {"H": 0, "B": 0, "E": 0, "G": 0, "I": 0, "T": 0, "S": 0, "-": 0}
        for key in ss_dict:
            ss = ss_dict[key][2]
            ss_types[ss] = ss_types.get(ss, 0) + 1

        total = len(ss_dict)
        if total > 0:
            features["helix_frac"] = (
                ss_types["H"] + ss_types["G"] + ss_types["I"]
            ) / total
            features["sheet_frac"] = (ss_types["E"] + ss_types["B"]) / total
            features["coil_frac"] = (
                ss_types["T"] + ss_types["S"] + ss_types["-"]
            ) / total
            features["exposure"] = np.mean([ss_dict[key][3] for key in ss_dict])
    except:
        features["helix_frac"] = np.nan
        features["sheet_frac"] = np.nan
        features["coil_frac"] = np.nan
        features["exposure"] = np.nan

    # Contact map features (simplified)
    ca_atoms = []
    for residue in residues:
        if "CA" in residue:
            ca_atoms.append(residue["CA"])

    if len(ca_atoms) > 1:
        coords = np.array([a.get_coord() for a in ca_atoms])

        # Radius of gyration
        center = coords.mean(axis=0)
        rg = np.sqrt(np.mean(np.sum((coords - center) ** 2, axis=1)))
        features["radius_gyration"] = rg

        # Contact density (pairs within 8A)
        from scipy.spatial.distance import pdist, squareform

        distances = squareform(pdist(coords))
        contacts = (distances < 8.0) & (distances > 0)
        features["contact_density"] = contacts.sum() / (
            len(ca_atoms) * (len(ca_atoms) - 1)
        )

        # Local packing (average neighbors within 10A per residue)
        neighbors = (distances < 10.0).sum(axis=1) - 1
        features["avg_neighbors"] = neighbors.mean()
        features["max_neighbors"] = neighbors.max()
    else:
        features["radius_gyration"] = np.nan
        features["contact_density"] = np.nan
        features["avg_neighbors"] = np.nan
        features["max_neighbors"] = np.nan

    return features


def build_structure_feature_matrix(sequences_df):
    """Build feature matrix from all PDB files"""
    all_features = []

    for rt_name in sequences_df["rt_name"]:
        pdb_path = f"data/structures/{rt_name}.pdb"
        try:
            feats = extract_pdb_features(pdb_path)
            feats["rt_name"] = rt_name
            all_features.append(feats)
        except Exception as e:
            print(f"Error processing {rt_name}: {e}")
            # Add empty features
            feats = {
                "rt_name": rt_name,
                "n_residues": np.nan,
                "helix_frac": np.nan,
                "sheet_frac": np.nan,
                "coil_frac": np.nan,
                "exposure": np.nan,
                "radius_gyration": np.nan,
                "contact_density": np.nan,
                "avg_neighbors": np.nan,
                "max_neighbors": np.nan,
            }
            all_features.append(feats)

    df = pd.DataFrame(all_features)
    return df


def lofo_cv_structures(X_struct, X_handcrafted, y, families, feature_mode="combined"):
    """LOFO-CV with structure features"""
    from sklearn.impute import SimpleImputer

    unique_families = np.unique(families)
    all_predictions = np.zeros(len(y))
    all_scores = np.zeros(len(y))

    for family in unique_families:
        test_mask = families == family
        train_mask = ~test_mask

        if len(np.unique(y[train_mask])) < 2:
            continue

        # Select features based on mode
        if feature_mode == "structure_only":
            X_train = X_struct[train_mask]
            X_test = X_struct[test_mask]
        elif feature_mode == "handcrafted_only":
            # Use contact features from hp1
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
            X_train = np.hstack([X_struct[train_mask], X_train_hc])
            X_test = np.hstack([X_struct[test_mask], X_test_hc])

        # Impute missing values
        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Train
        model = Ridge(alpha=0.1)
        model.fit(X_train, y[train_mask])

        scores = model.predict(X_test)
        train_scores = model.predict(X_train)

        # Optimize threshold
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

    return f1, retro_tp, all_predictions


def main():
    print("=" * 60)
    print("HP2: Structure-Based Approach")
    print("=" * 60)

    # Load sequence data
    sequences_df = pd.read_csv("data/rt_sequences.csv")
    features_df = pd.read_csv("data/handcrafted_features.csv")
    features_df = (
        features_df.set_index("rt_name").reindex(sequences_df["rt_name"]).reset_index()
    )

    y = sequences_df["active"].values
    families = sequences_df["rt_family"].values

    print(f"\nExtracting structure features from {len(sequences_df)} PDB files...")
    struct_df = build_structure_feature_matrix(sequences_df)

    # Get numeric columns (exclude rt_name)
    struct_cols = [c for c in struct_df.columns if c != "rt_name"]
    X_struct = struct_df[struct_cols].fillna(struct_df[struct_cols].median()).values

    print(f"Extracted {len(struct_cols)} structural features")
    print(f"  Features: {struct_cols}")

    # Test different approaches
    print("\n" + "=" * 60)
    print("TESTING APPROACHES")
    print("=" * 60)

    # 1. Structure-only
    print("\n1. Structure-only features:")
    f1, retro_tp, _ = lofo_cv_structures(
        X_struct, features_df, y, families, "structure_only"
    )
    print(f"   F1: {f1:.3f}, Retroviral TP: {retro_tp}/12")

    # 2. Handcrafted-only (contact features from hp1)
    print("\n2. Handcrafted contact features (baseline):")
    f1_hc, retro_tp_hc, _ = lofo_cv_structures(
        X_struct, features_df, y, families, "handcrafted_only"
    )
    print(f"   F1: {f1_hc:.3f}, Retroviral TP: {retro_tp_hc}/12")

    # 3. Combined
    print("\n3. Combined structure + handcrafted:")
    f1_comb, retro_tp_comb, _ = lofo_cv_structures(
        X_struct, features_df, y, families, "combined"
    )
    print(f"   F1: {f1_comb:.3f}, Retroviral TP: {retro_tp_comb}/12")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Approach':<30}{'F1':<12}{'Retro TP'}")
    print("-" * 60)
    print(f"{'Structure-only':<30}{f1:<12.3f}{retro_tp}/12")
    print(f"{'Handcrafted (baseline)':<30}{f1_hc:<12.3f}{retro_tp_hc}/12")
    print(f"{'Combined':<30}{f1_comb:<12.3f}{retro_tp_comb}/12")
    print("-" * 60)

    best_f1 = max(f1, f1_hc, f1_comb)
    best_retro = max(retro_tp, retro_tp_hc, retro_tp_comb)
    print(f"\nBest: F1={best_f1:.3f}, Retroviral={best_retro}/12")

    if best_retro > 6:
        print("✓ IMPROVEMENT over hp1!")
    elif best_retro == 6 and best_f1 > 0.615:
        print("✓ Better F1 with same Retroviral recall")
    else:
        print("~ Similar to hp1 baseline")


if __name__ == "__main__":
    main()
