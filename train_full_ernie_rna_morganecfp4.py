# === train_full_ernie_rna_morganecfp4.py ===
"""
Training script for embedding-only bilateral cross-attention model on the full dataset (no cross-validation).

Usage example:
    python train_full_ernie_rna_morganecfp4.py --csv_path dataset/5_ERNIE-RNA_MorganECFP4.parquet --out_dir ./outputs/5_ERNIE-RNA_MorganECFP4_nofold --epochs 200
Outputs:
 - saved model checkpoint (model.pt)
 - training logs (train_log.csv)

Notes:
 - Assumes embedding columns are named 'RNA_embedding' and 'molecule_embedding' in the CSV.
 - Assumes a 'Bind' column (0/1), 'pKd' for -log(Kd) (may be NaN), 'IC50_p' for -log(IC50) (may be NaN).
 - Trains on the entire dataset (no fold splitting).
"""
import argparse
import ast
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Dataset and collate_fn (same as reference)
class EmbeddingBindingDataset(Dataset):
    def __init__(self, df: pd.DataFrame, rna_col='RNA_embedding', mol_col='molecule_embedding',
                 bind_col='Bind', kd_col='pKd', ic50_col='IC50_p'):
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

# Model (same as reference)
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

# Training utils (same as reference)
def train_one_epoch(model, loader, opt, device, loss_weights=(1.0, 1.0, 1.0)):
    model.train()
    total_loss = 0.0
    bce_loss = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss(reduction='mean')
    
    for batch in loader:
        rna = batch['rna'].to(device)
        mol = batch['mol'].to(device)
        bind = batch['bind'].to(device)
        kd = batch['kd'].to(device)
        ic50 = batch['ic50'].to(device)
        kd_mask = batch['kd_mask'].to(device)
        ic50_mask = batch['ic50_mask'].to(device)
        
        opt.zero_grad()
        bind_logits, kd_pred, ic50_pred = model(rna, mol)
        
        loss_bind = bce_loss(bind_logits, bind)
        loss_kd = mse(kd_pred[kd_mask], kd[kd_mask]) if kd_mask.any() else torch.tensor(0.0, device=device)
        loss_ic50 = mse(ic50_pred[ic50_mask], ic50[ic50_mask]) if ic50_mask.any() else torch.tensor(0.0, device=device)
        loss = loss_weights[0] * loss_bind + loss_weights[1] * loss_kd + loss_weights[2] * loss_ic50
        loss.backward()
        opt.step()
        
        total_loss += loss.item() * rna.size(0)
    
    return total_loss / len(loader.dataset)

def evaluate_epoch(model, loader, device):
    model.eval()
    preds = {'bind_logits': [], 'bind_prob': [], 'kd_pred': [], 'kd_true': [], 'ic50_pred': [], 'ic50_true': [], 'kd_mask': [], 'ic50_mask': []}

    sigmoid = nn.Sigmoid()
    with torch.no_grad():
        for batch in loader:
            rna = batch['rna'].to(device)
            mol = batch['mol'].to(device)
            bind = batch['bind'].to(device)
            kd = batch['kd'].to(device)
            ic50 = batch['ic50'].to(device)
            kd_mask = batch['kd_mask']
            ic50_mask = batch['ic50_mask']

            bind_logits, kd_pred, ic50_pred = model(rna, mol)
            bind_prob = sigmoid(bind_logits)

            preds['bind_logits'].append(bind_logits.cpu().numpy())
            preds['bind_prob'].append(bind_prob.cpu().numpy())
            preds['kd_pred'].append(kd_pred.cpu().numpy())
            preds['kd_true'].append(kd.cpu().numpy())
            preds['ic50_pred'].append(ic50_pred.cpu().numpy())
            preds['ic50_true'].append(ic50.cpu().numpy())
            preds['kd_mask'].append(kd_mask.cpu().numpy())
            preds['ic50_mask'].append(ic50_mask.cpu().numpy())

    for k in preds.keys():
        preds[k] = np.concatenate(preds[k], axis=0)
    return preds

# Main training loop (no fold splitting)
def main(args):

    if args.csv_path.endswith('.parquet'):
        df = pd.read_parquet(args.csv_path)
    else:
        df = pd.read_csv(args.csv_path)
        for col in [args.rna_col, args.mol_col]:
            if df[col].dtype == object:
                df[col] = df[col].apply(ast.literal_eval)

    # Remove rows with the evaluation sequence
    eval_seq = "GGCAGAUCUGAGCCUGGGAGCUCUCUGCC"
    if 'Target_RNA_sequence' in df.columns:
        df = df[df['Target_RNA_sequence'] != eval_seq]

    # Shuffle the dataframe to match DataLoader batching
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    if 'Bind' not in df.columns:
        raise ValueError("CSV must contain 'Bind' column with 0/1 values indicating known binders.")
    
    kd_col = args.kd_col
    ic50_col = args.ic50_col
    if kd_col not in df.columns:
        df[kd_col] = np.nan
    if ic50_col not in df.columns:
        df[ic50_col] = np.nan
    
    df[kd_col] = pd.to_numeric(df[kd_col], errors='coerce')
    df[ic50_col] = pd.to_numeric(df[ic50_col], errors='coerce')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    

    train_ds = EmbeddingBindingDataset(df, rna_col=args.rna_col, mol_col=args.mol_col, bind_col='Bind', kd_col=kd_col, ic50_col=ic50_col)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    rna_dim = train_ds[0]['rna'].shape[0]
    mol_dim = train_ds[0]['mol'].shape[0]
    
    model = BilateralCrossAttentionModel(rna_dim=rna_dim, mol_dim=mol_dim, model_dim=args.model_dim, nheads=args.nheads, dropout=args.dropout)
    model.to(device)
    
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    best_train_loss = float('inf')
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, opt, device, loss_weights=(args.w_bind, args.w_kd, args.w_ic50))
        train_preds = evaluate_epoch(model, train_loader, device)
        
        import sklearn.metrics as skm
        train_bind_logits = train_preds['bind_logits']
        train_bind = df['Bind'].values
        
        bce = nn.BCEWithLogitsLoss()
        train_bce = bce(torch.tensor(train_bind_logits), torch.tensor(train_bind, dtype=torch.float32)).item()
        
        kd_mask = train_preds['kd_mask'].astype(bool)
        if kd_mask.any():
            train_kd_mse = np.mean((train_preds['kd_pred'][kd_mask] - train_preds['kd_true'][kd_mask]) ** 2)
        else:
            train_kd_mse = 0.0
        ic_mask = train_preds['ic50_mask'].astype(bool)
        if ic_mask.any():
            train_ic_mse = np.mean((train_preds['ic50_pred'][ic_mask] - train_preds['ic50_true'][ic_mask]) ** 2)
        else:
            train_ic_mse = 0.0
        
        train_pred_labels = (train_preds['bind_logits'] > 0).astype(int)
        train_accuracy = (train_pred_labels == train_bind).mean()
        
        train_loss_total = args.w_bind * train_bce + args.w_kd * train_kd_mse + args.w_ic50 * train_ic_mse
        
        print(f"Epoch {epoch+1}/{args.epochs} - train_loss: {train_loss:.4f} total_loss: {train_loss_total:.4f} train_acc: {train_accuracy:.4f} (bce:{train_bce:.4f} kd_mse:{train_kd_mse:.4f} ic_mse:{train_ic_mse:.4f})")
        
        if train_loss_total < best_train_loss:
            best_train_loss = train_loss_total
            os.makedirs(args.out_dir, exist_ok=True)
            torch.save({'model_state_dict': model.state_dict(), 'args': vars(args)}, os.path.join(args.out_dir, f'model.pt'))

    # Save predictions for reporting
    pred_results = {
        'bind_logits': train_preds['bind_logits'].tolist(),
        'bind_prob': train_preds['bind_prob'].tolist(),
        'bind_true': train_bind.tolist(),
        'kd_pred': train_preds['kd_pred'].tolist(),
        'kd_true': train_preds['kd_true'].tolist(),
        'kd_mask': train_preds['kd_mask'].tolist(),
        'ic50_pred': train_preds['ic50_pred'].tolist(),
        'ic50_true': train_preds['ic50_true'].tolist(),
        'ic50_mask': train_preds['ic50_mask'].tolist(),
    }
    pred_path = os.path.join(args.out_dir, f'predictions.json')
    with open(pred_path, 'w') as f:
        import json
        json.dump(pred_results, f, indent=2)
    print(f"Saved predictions to {pred_path}")


def to_python_type(obj):
    if isinstance(obj, dict):
        return {k: to_python_type(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_python_type(v) for v in obj]
    elif isinstance(obj, np.generic):
        return obj.item()
    else:
        return obj

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_path', type=str, required=True)
    parser.add_argument('--out_dir', type=str, default='./outputs')
    parser.add_argument('--rna_col', type=str, default='RNA_embedding')
    parser.add_argument('--mol_col', type=str, default='molecule_embedding')
    parser.add_argument('--kd_col', type=str, default='Kd(M)')
    parser.add_argument('--ic50_col', type=str, default='IC50(M)')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--model_dim', type=int, default=256)
    parser.add_argument('--nheads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--w_bind', type=float, default=1.0)
    parser.add_argument('--w_kd', type=float, default=0.001)
    parser.add_argument('--w_ic50', type=float, default=0.000)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    main(args)
