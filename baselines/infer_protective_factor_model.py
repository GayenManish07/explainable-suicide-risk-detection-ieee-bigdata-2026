import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
import os
import sys
import gc
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protective_factor_aware_model import ProtectiveFactorAwareModel
from train_protective_factor_model import RISK_FACTORS, PROTECTIVE_FACTORS, RISK_LEVELS, get_sbert_embeddings

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REVERSE_RISK_LEVELS = {v: k for k, v in RISK_LEVELS.items()}

class TestDataset(Dataset):
    def __init__(self, embeddings):
        self.embeddings = embeddings
        
    def __len__(self):
        return len(self.embeddings)
        
    def __getitem__(self, idx):
        emb = self.embeddings[idx].unsqueeze(0)
        interval = torch.tensor([1.0], dtype=torch.float32)
        return emb, interval

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "preprocessed_test.csv"))
    
    # Generate Embeddings
    embeddings = get_sbert_embeddings(df['post'].astype(str).tolist(), device=device)
    
    test_dataset = TestDataset(embeddings)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Load Model
    model = ProtectiveFactorAwareModel().to(device)
    ckpt_path = os.path.join(BASE_DIR, "checkpoints", "paper_model_best.pt")
    try:
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"Successfully loaded {ckpt_path}")
    except:
        print(f"Warning: {ckpt_path} not found. Running with untrained weights!")
        
    model.eval()
    
    all_pred_sr = []
    all_pred_rf = []
    all_pred_pf = []
    
    print("Running Inference on Test Set...")
    with torch.no_grad():
        for embs, intervals in tqdm(test_loader):
            embs, intervals = embs.to(device), intervals.to(device)
            outputs = model(embs, intervals)
            y_sr_logits, y_rf_logits, y_pf_logits, _, _, _ = outputs
            
            pred_sr = torch.argmax(y_sr_logits, dim=1)
            pred_rf = (torch.sigmoid(y_rf_logits) > 0.5).int()
            pred_pf = (torch.sigmoid(y_pf_logits) > 0.5).int()
            
            all_pred_sr.extend(pred_sr.cpu().numpy())
            all_pred_rf.extend(pred_rf.cpu().numpy())
            all_pred_pf.extend(pred_pf.cpu().numpy())
            
    # Format Output
    predictions = []
    for i, row in df.iterrows():
        risk_class = REVERSE_RISK_LEVELS[all_pred_sr[i]]
        
        # Merge predicted factors
        predicted_factors = []
        for j, rf in enumerate(RISK_FACTORS):
            if all_pred_rf[i][j] == 1:
                predicted_factors.append(rf)
        for k, pf in enumerate(PROTECTIVE_FACTORS):
            if all_pred_pf[i][k] == 1:
                predicted_factors.append(pf)
                
        # The paper architecture is a classifier, not an extractive model.
        # We cannot generate exact text evidence spans from this architecture.
        # So we leave it empty.
        evidence = ""
        
        predictions.append({
            "row_id": row.get('row_id', f"P{i:05d}"),
            "risk_level": risk_class,
            "evidence": evidence,
            "factors": list(set(predicted_factors))
        })
        
    out_df = pd.DataFrame(predictions)
    out_path = os.path.join(BASE_DIR, "submissions", "paper_predictions.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved inference predictions to {out_path}!")

if __name__ == '__main__':
    main()
