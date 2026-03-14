import os
import ast
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Dataset and collate_fn (same as train script)
class EmbeddingBindingDataset(Dataset):
    def __init__(self, df: pd.DataFrame, rna_col='RNA_embedding', mol_col='molecule_embedding',
        bind_col='bind', kd_col='pKd', ic50_col='IC50_p'):
        
        self.df = df.reset_index(drop=True)
        self.rna_col = rna_col
        self.mol_col = mol_col
        self.bind_col = bind_col
        self.kd_col = kd_col
        self.ic50_col = ic50_col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rna = np.asarray(row[self.rna_col], dtype=np.float32)
        mol = np.asarray(row[self.mol_col], dtype=np.float32)
        bind = np.float32(row[self.bind_col])

        kd = row.get(self.kd_col, np.nan)
        ic50 = row.get(self.ic50_col, np.nan)

        kd = np.float32(kd) if (pd.notna(kd)) else np.nan
        ic50 = np.float32(ic50) if (pd.notna(ic50)) else np.nan

        sample = {
            'rna': torch.from_numpy(rna),
            'mol': torch.from_numpy(mol),
            'bind': torch.tensor(bind, dtype=torch.float32),
            'kd': torch.tensor(kd, dtype=torch.float32) if not np.isnan(kd) else torch.tensor(np.nan, dtype=torch.float32),
            'ic50': torch.tensor(ic50, dtype=torch.float32) if not np.isnan(ic50) else torch.tensor(np.nan, dtype=torch.float32),
        }
        return sample

def collate_fn(batch):
    rnas = [b['rna'] for b in batch]
    mols = [b['mol'] for b in batch]
    binds = torch.stack([b['bind'] for b in batch])
    kds = torch.stack([b['kd'] for b in batch])
    ic50s = torch.stack([b['ic50'] for b in batch])

    kd_mask = ~torch.isnan(kds)
    ic50_mask = ~torch.isnan(ic50s)

    kds[~kd_mask] = 0.0
    ic50s[~ic50_mask] = 0.0

    rnas = torch.stack([r.float() for r in rnas])
    mols = torch.stack([m.float() for m in mols])

    return {
        'rna': rnas,
        'mol': mols,
        'bind': binds,
        'kd': kds,
        'ic50': ic50s,
        'kd_mask': kd_mask,
        'ic50_mask': ic50_mask,
    }

class BilateralCrossAttentionModel(nn.Module):
    def __init__(self, rna_dim, mol_dim, model_dim, nheads, dropout):
        super().__init__()
        self.rna_proj = nn.Linear(rna_dim, model_dim)
        self.mol_proj = nn.Linear(mol_dim, model_dim)
        self.attn_rna_on_mol = nn.MultiheadAttention(embed_dim=model_dim, num_heads=nheads, dropout=dropout, batch_first=True)
        self.attn_mol_on_rna = nn.MultiheadAttention(embed_dim=model_dim, num_heads=nheads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim),
            nn.ReLU(),
            nn.LayerNorm(model_dim)
        )
        self.classifier = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.ReLU(),
            nn.Linear(model_dim, model_dim // 2),
            nn.ReLU(),
            nn.Linear(model_dim // 2, 1)
        )
        self.kd_head = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.ReLU(),
            nn.Linear(model_dim, model_dim // 2),
            nn.ReLU(),
            nn.Linear(model_dim // 2, 1)
        )
        self.ic50_head = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.ReLU(),
            nn.Linear(model_dim, model_dim // 2),
            nn.ReLU(),
            nn.Linear(model_dim // 2, 1)
        )

    def forward(self, rna_emb, mol_emb):
        r = self.rna_proj(rna_emb)
        m = self.mol_proj(mol_emb)
        r_seq = r.unsqueeze(1)
        m_seq = m.unsqueeze(1)
        r_attended, _ = self.attn_rna_on_mol(query=r_seq, key=m_seq, value=m_seq)
        m_attended, _ = self.attn_mol_on_rna(query=m_seq, key=r_seq, value=r_seq)
        r_attended = r_attended.squeeze(1)
        m_attended = m_attended.squeeze(1)
        combined = torch.cat([r_attended, m_attended], dim=-1)
        fused = self.ff(combined)
        bind_logits = self.classifier(fused).squeeze(-1)
        kd_pred = self.kd_head(fused).squeeze(-1)
        ic50_pred = self.ic50_head(fused).squeeze(-1)
        return bind_logits, kd_pred, ic50_pred

def evaluate(model, loader, device):
    model.eval()
    all_logits = []
    all_binds = []
    with torch.no_grad():
        for batch in loader:
            rna = batch['rna'].to(device)
            mol = batch['mol'].to(device)
            bind = batch['bind'].cpu().numpy()
            logits, _, _ = model(rna, mol)
            all_logits.append(logits.cpu().numpy())
            all_binds.append(bind)
    all_logits = np.concatenate(all_logits)
    all_binds = np.concatenate(all_binds)
    return all_logits, all_binds

def enrichment_factor(y_true, y_score, top_percent):
    N = len(y_true)
    n_actives = np.sum(y_true)
    top_n = int(np.ceil(N * top_percent / 100))
    idx_sorted = np.argsort(-y_score)[:top_n]
    n_top_actives = np.sum(y_true[idx_sorted])
    ef = (n_top_actives / top_n) / (n_actives / N) if n_actives > 0 else np.nan
    return ef, n_top_actives, top_n, idx_sorted

def main():
    # Paths
    model_path = 'outputs/5_ERNIE-RNA_MorganECFP4_nofold/model.pt'
    test_path = 'dataset/test_ERNIE-RNA_MorganECFP4.parquet'

    # Load test datass
    df = pd.read_parquet(test_path)
    df['bind'] = df['ligand_id'].astype(str).str.startswith('hit')
    print(df)

    # # No need for ast.literal_eval
    ligand_col = None
    for col in ['ligand_id']:
        if col in df.columns:
            ligand_col = col
            break
    if ligand_col is None:
        raise ValueError("Test data must contain a 'Ligand_ID' or 'ligand_id' column.")

    # # Create true labels from Ligand_ID or ligand_id
    ligand_ids = df[ligand_col].astype(str)
    y_true = ligand_ids.str.startswith('hit').astype(int).values

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_ds = EmbeddingBindingDataset(df, bind_col='bind' if 'bind' in df.columns else df.columns[-1])
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, collate_fn=collate_fn)

    # Load model config and weights
    checkpoint = torch.load(model_path, map_location=device)
    args = checkpoint['args']
    rna_dim = test_ds[0]['rna'].shape[0]
    mol_dim = test_ds[0]['mol'].shape[0]
    model = BilateralCrossAttentionModel(
        rna_dim=rna_dim,
        mol_dim=mol_dim,
        model_dim=args['model_dim'],
        nheads=args['nheads'],
        dropout=args['dropout']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    # Evaluate
    logits, _ = evaluate(model, test_loader, device)
    bind_prob = torch.sigmoid(torch.tensor(logits)).numpy()

    # Compute EF for 2%, 3%, 5% and save results
    ef_results = []
    for pct in [2, 3, 5]:
        ef, n_top_actives, top_n, idx_sorted = enrichment_factor(y_true, bind_prob, pct)
        print(f'EF{pct}: {ef:.3f} (Top {top_n} samples, {n_top_actives} actives)')
        ef_results.append({
            'EF_percent': pct,
            'EF': ef,
            'Top_N': top_n,
            'Top_Actives': n_top_actives
        })

    # Save EF to CSV
    ef_df = pd.DataFrame(ef_results)
    ef_df.to_csv('EF_results.csv', index=False)
    print('Saved EF results to EF_results.csv')

    # Save results for confusion matrix
    # Use threshold 0.5 for bind_prob
    y_pred = (bind_prob >= 0.5).astype(int)
    cm_df = pd.DataFrame({
        ligand_col: ligand_ids,
        'True_Label': y_true,
        'Pred_Label': y_pred,
        'Bind_Prob': bind_prob
    })
    cm_df.to_csv('confusion_matrix_results.csv', index=False)
    print('Saved confusion matrix results to confusion_matrix_results.csv')
    
if __name__ == '__main__':
    main()
