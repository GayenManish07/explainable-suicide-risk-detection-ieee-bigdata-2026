import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModel
import os
import sys
import ast
import gc
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protective_factor_aware_model import ProtectiveFactorAwareModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RISK_FACTORS = [
    "mental health issues", "physical health/characteristic", "substance use",
    "hopelessness", "emotion dysregulation", "low self-esteem",
    "poor school performance", "low socio-economic status", "interpersonal violence",
    "prior self-harm or suicidal thought/attempt", "poor social support",
    "interpersonal difficulty", "dysfunctional family", "exposure to others' suicide",
    "stressful life event", "traumatic experience", "cognitive deficits",
    "suicide means (with access)", "sexual orientation related issues"
]
PROTECTIVE_FACTORS = [
    "social support", "coping strategy", "psychological capital",
    "sense of responsibility", "meaning in life"
]
RISK_LEVELS = {"Indicator": 0, "Ideation": 1, "Behavior": 2, "Attempt": 3}

def parse_factors(factors_str):
    if pd.isna(factors_str) or factors_str == "":
        return []
    try:
        parsed = ast.literal_eval(factors_str)
        if isinstance(parsed, list):
            return [str(x).strip().lower() for x in parsed]
    except:
        pass
    return [x.strip().lower() for x in str(factors_str).split(',') if x.strip()]

def get_sbert_embeddings(texts, batch_size=32, device='cuda'):
    print("Generating SBERT Embeddings...")
    tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-mpnet-base-v2')
    model = AutoModel.from_pretrained('sentence-transformers/all-mpnet-base-v2').to(device)
    model.eval()
    
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i+batch_size]
        encoded_input = tokenizer(batch_texts, padding=True, truncation=True, max_length=256, return_tensors='pt').to(device)
        with torch.no_grad():
            model_output = model(**encoded_input)
            
        # Mean Pooling
        attention_mask = encoded_input['attention_mask']
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        all_embeddings.append(embeddings.cpu())
        
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cat(all_embeddings, dim=0)

class PostDataset(Dataset):
    def __init__(self, embeddings, risk_levels, rf_labels, pf_labels):
        self.embeddings = embeddings
        self.risk_levels = risk_levels
        self.rf_labels = rf_labels
        self.pf_labels = pf_labels
        
    def __len__(self):
        return len(self.embeddings)
        
    def __getitem__(self, idx):
        # We simulate seq_len = 1
        emb = self.embeddings[idx].unsqueeze(0) # [1, 768]
        interval = torch.tensor([1.0], dtype=torch.float32)
        return emb, interval, self.risk_levels[idx], self.rf_labels[idx], self.pf_labels[idx]

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "preprocessed_train.csv"))
    
    # Preprocess Targets
    y_sr = torch.tensor([RISK_LEVELS.get(str(r).strip(), 0) for r in df['suicide risk']], dtype=torch.long)
    
    y_rf = torch.zeros(len(df), len(RISK_FACTORS), dtype=torch.float32)
    y_pf = torch.zeros(len(df), len(PROTECTIVE_FACTORS), dtype=torch.float32)
    
    for i, row in df.iterrows():
        facs = parse_factors(row.get('factors', ''))
        for f in facs:
            for j, rf in enumerate(RISK_FACTORS):
                if f == rf.lower(): y_rf[i, j] = 1.0
            for k, pf in enumerate(PROTECTIVE_FACTORS):
                if f == pf.lower(): y_pf[i, k] = 1.0
                
    # Generate SBERT Embeddings
    embeddings = get_sbert_embeddings(df['post'].astype(str).tolist(), device=device)
    
    # 80:20 Split
    indices = np.arange(len(df))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=y_sr.numpy())
    
    train_dataset = PostDataset(embeddings[train_idx], y_sr[train_idx], y_rf[train_idx], y_pf[train_idx])
    val_dataset = PostDataset(embeddings[val_idx], y_sr[val_idx], y_rf[val_idx], y_pf[val_idx])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Initialize Model
    model = ProtectiveFactorAwareModel().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    
    best_f1 = 0
    epochs = 15
    
    print("\nStarting Training (80:20 Split)...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for embs, intervals, tgt_sr, tgt_rf, tgt_pf in train_loader:
            embs, intervals, tgt_sr, tgt_rf, tgt_pf = embs.to(device), intervals.to(device), tgt_sr.to(device), tgt_rf.to(device), tgt_pf.to(device)
            
            optimizer.zero_grad()
            outputs = model(embs, intervals)
            targets = (tgt_sr, tgt_rf, tgt_pf)
            loss, _, _, _ = model.compute_loss(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # Validation
        model.eval()
        val_loss = 0
        all_pred_sr, all_true_sr = [], []
        all_pred_rf, all_true_rf = [], []
        all_pred_pf, all_true_pf = [], []
        
        with torch.no_grad():
            for embs, intervals, tgt_sr, tgt_rf, tgt_pf in val_loader:
                embs, intervals, tgt_sr, tgt_rf, tgt_pf = embs.to(device), intervals.to(device), tgt_sr.to(device), tgt_rf.to(device), tgt_pf.to(device)
                outputs = model(embs, intervals)
                y_sr_logits, y_rf_logits, y_pf_logits, _, _, _ = outputs
                
                loss, _, _, _ = model.compute_loss(outputs, (tgt_sr, tgt_rf, tgt_pf))
                val_loss += loss.item()
                
                pred_sr = torch.argmax(y_sr_logits, dim=1)
                pred_rf = (torch.sigmoid(y_rf_logits) > 0.5).float()
                pred_pf = (torch.sigmoid(y_pf_logits) > 0.5).float()
                
                all_pred_sr.extend(pred_sr.cpu().numpy())
                all_true_sr.extend(tgt_sr.cpu().numpy())
                
                all_pred_rf.append(pred_rf.cpu().numpy())
                all_true_rf.append(tgt_rf.cpu().numpy())
                
                all_pred_pf.append(pred_pf.cpu().numpy())
                all_true_pf.append(tgt_pf.cpu().numpy())
                
        # Calculate Metrics
        macro_f1_sr = f1_score(all_true_sr, all_pred_sr, average='macro')
        
        y_true_factors = np.hstack((np.vstack(all_true_rf), np.vstack(all_true_pf)))
        y_pred_factors = np.hstack((np.vstack(all_pred_rf), np.vstack(all_pred_pf)))
        macro_f1_factors = f1_score(y_true_factors, y_pred_factors, average='macro', zero_division=0)
        
        overall_score = (macro_f1_sr + macro_f1_factors) / 2
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f} | Val SR F1: {macro_f1_sr:.4f} | Val Factors F1: {macro_f1_factors:.4f}")
        
        ckpt_path = os.path.join(BASE_DIR, "checkpoints", "paper_model_best.pt")
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        if overall_score > best_f1:
            best_f1 = overall_score
            torch.save(model.state_dict(), ckpt_path)
            
    print(f"\nTraining completed! Best Validation Overall F1: {best_f1:.4f}")
    print(f"Model weights saved to {ckpt_path}")

if __name__ == '__main__':
    main()
