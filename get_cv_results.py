

import json
from glob import glob
import os
import pandas as pd
import numpy as np

# ----------------------------
# Helpers (move up so they're defined before use)
# ----------------------------
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
def masked_srcc(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = x != 0
    if mask.sum() < 2:
        return np.nan
    return spearmanr(x[mask], y[mask]).correlation

def auroc(bind_true, bind_prob):
    y_true = np.asarray(bind_true, dtype=int)
    y_score = np.asarray(bind_prob, dtype=float)
    return roc_auc_score(y_true, y_score)



# Aggregate fold-wise accuracy, SRCC, and AUROC for each RNA-molecule pair
pattern = os.path.join("outputs_new", "*", "cv_results.json")
paths = sorted(glob(pattern))
acc_dict = {}
srcc_dict = {}
auroc_dict = {}
for p in paths:
    folder = os.path.basename(os.path.dirname(p))
    parts = folder.split("_")
    molecule = parts[-1]
    rna = parts[1]
    with open(p, "r") as f:
        data = json.load(f)
    accs = [d.get("accuracy") for d in data if isinstance(d, dict) and "accuracy" in d]
    srccs = []
    aurocs = []
    for d in data:
        pred_file = d.get("predictions_file")
        if pred_file and os.path.exists(pred_file):
            with open(pred_file, "r") as pf:
                pred_data = json.load(pf)
            kd_true = pred_data.get("kd_true")
            kd_pred = pred_data.get("kd_pred")
            bind_true = pred_data.get("bind_true")
            bind_prob = pred_data.get("bind_prob")
            if kd_true is not None and kd_pred is not None:
                srccs.append(masked_srcc(kd_true, kd_pred))
            if bind_true is not None and bind_prob is not None:
                aurocs.append(auroc(bind_true, bind_prob))
    key = (rna, molecule)
    acc_dict.setdefault(key, []).extend(accs)
    srcc_dict.setdefault(key, []).extend(srccs)
    auroc_dict.setdefault(key, []).extend(aurocs)

# Build mean±std tables for accuracy, SRCC, AUROC
all_rnas = sorted(set(r for r, m in acc_dict.keys()))
all_mols = sorted(set(m for r, m in acc_dict.keys()))
def build_table(metric_dict, rnas, mols):
    table = pd.DataFrame(index=rnas, columns=mols, dtype=object)
    for rna in rnas:
        for mol in mols:
            vals = metric_dict.get((rna, mol), [])
            if vals:
                mean = np.mean(vals)
                std = np.std(vals)
                table.loc[rna, mol] = f"{mean:.3f} ± {std:.3f}"
            else:
                table.loc[rna, mol] = ""
    # Add Mol_Avg ± Std (row-wise)
    row_means = []
    row_stds = []
    for rna in rnas:
        vals = [v for v in [metric_dict.get((rna, mol), []) for mol in mols] if v]
        flat = [item for sublist in vals for item in sublist]
        if flat:
            row_means.append(np.mean(flat))
            row_stds.append(np.std(flat))
        else:
            row_means.append(np.nan)
            row_stds.append(np.nan)
    table["Mol_Avg ± Std"] = [f"{m:.3f} ± {s:.3f}" if not np.isnan(m) else "" for m, s in zip(row_means, row_stds)]
    # Add RNA_Avg ± Std (column-wise + overall)
    summary_row = []
    for mol in mols:
        vals = [v for v in [metric_dict.get((rna, mol), []) for rna in rnas] if v]
        flat = [item for sublist in vals for item in sublist]
        if flat:
            mean = np.mean(flat)
            std = np.std(flat)
            summary_row.append(f"{mean:.3f} ± {std:.3f}")
        else:
            summary_row.append("")
    all_vals = [item for sublist in metric_dict.values() for item in sublist]
    if all_vals:
        overall = f"{np.mean(all_vals):.3f} ± {np.std(all_vals):.3f}"
    else:
        overall = ""
    summary_row.append(overall)
    table.loc["RNA_Avg ± Std"] = summary_row
    return table

acc_table = build_table(acc_dict, all_rnas, all_mols)
srcc_table = build_table(srcc_dict, all_rnas, all_mols)
auroc_table = build_table(auroc_dict, all_rnas, all_mols)

print("\n=== Accuracy (mean±std across folds) ===")
print(acc_table)

print("\n=== SRCC(kd_true, kd_pred) with kd_true==0 masked (mean±std across folds) ===")
print(srcc_table)

print("\n=== AUROC(bind_true, bind_prob) (mean±std across folds) ===")
print(auroc_table)

# Save
acc_table.to_csv("table_accuracy_fmt.csv")
srcc_table.to_csv("table_SRCC_kd_pred_fmt.csv")
auroc_table.to_csv("table_AUROC_bind_fmt.csv")
