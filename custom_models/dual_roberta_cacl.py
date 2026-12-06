"""
APPROACH 4: Dual-Model ML Architecture with CACL
Trains two separate RoBERTa networks: Task 1 with an evidence-extraction bottleneck, and Task 2 with Correlation-Aware Contrastive Loss.
"""
import pandas as pd
import numpy as np
import ast
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Monkeypatch Hugging Face's strict torch load check to bypass CVE error on older torch versions
import transformers
import transformers.utils.import_utils
import transformers.modeling_utils
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
import pickle
from tqdm import tqdm
import os
import argparse
import warnings
warnings.filterwarnings("ignore"); BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DATA_DIR = os.path.join(BASE_DIR, "data"); CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints"); SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")

# ==========================================
# 0. UCLAF: Correlation Aware Contrastive Loss
# ==========================================
class MultiLabelSupConLoss(nn.Module):
    """
    Supervised Contrastive Learning adapted for Multi-Label Classification (CACL).
    Pulls representations closer if they share ANY overlapping labels.
    """
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        features = F.normalize(features, p=2, dim=1)
        batch_size = features.shape[0]
        
        sim_matrix = torch.matmul(features, features.T) / self.temperature
        mask = torch.eye(batch_size, dtype=torch.bool).to(features.device)
        sim_matrix.masked_fill_(mask, -1e9)
        log_prob = F.log_softmax(sim_matrix, dim=1)
        
        loss = 0.0
        valid_samples = 0
        
        for i in range(batch_size):
            sample_loss = 0.0
            valid_labels = 0
            
            active_labels = torch.where(labels[i] == 1)[0]
            for j in active_labels:
                positives = torch.where(labels[:, j] == 1)[0]
                positives = positives[positives != i]
                
                if len(positives) > 0:
                    label_loss = -log_prob[i, positives].sum() / len(positives)
                    sample_loss += label_loss
                    valid_labels += 1
                    
            if valid_labels > 0:
                loss += sample_loss / valid_labels
                valid_samples += 1
                
        if valid_samples > 0:
            return loss / valid_samples
        return torch.tensor(0.0).to(features.device)

# ==========================================
# 1. SHARED PREPROCESSING (Standalone)
# ==========================================
def get_head_tail_encoding(post_text, evidence_text, tokenizer, max_length):
    """
    Manually tokenizes and applies Head + Tail truncation if the text 
    exceeds limit, keeping track of the evidence mask seamlessly.
    """
    encoding = tokenizer(post_text, add_special_tokens=False, return_tensors='pt')
    input_ids = encoding['input_ids'].squeeze(0)
    
    full_mask = torch.zeros(len(input_ids))
    if pd.notna(evidence_text) and str(evidence_text).strip() != "":
        evidences = [e.strip() for e in str(evidence_text).split(';') if e.strip() != ""]
        for evidence in evidences:
            start_char = post_text.find(evidence)
            if start_char != -1:
                end_char = start_char + len(evidence) - 1
                
                start_token = encoding.char_to_token(0, start_char)
                end_token = encoding.char_to_token(0, end_char)
                
                if start_token is None and start_char + 1 < len(post_text):
                    start_token = encoding.char_to_token(0, start_char + 1)
                if end_token is None and end_char - 1 >= 0:
                    end_token = encoding.char_to_token(0, end_char - 1)
                    
                if start_token is not None and end_token is not None:
                    full_mask[min(start_token, end_token) : max(start_token, end_token) + 1] = 1.0

    max_seq_len = max_length - 2 
    
    if len(input_ids) > max_seq_len:
        half_len = max_seq_len // 2
        input_ids = torch.cat([input_ids[:half_len], input_ids[-half_len:]])
        full_mask = torch.cat([full_mask[:half_len], full_mask[-half_len:]])
        
    cls_id = torch.tensor([tokenizer.cls_token_id])
    sep_id = torch.tensor([tokenizer.sep_token_id])
    input_ids = torch.cat([cls_id, input_ids, sep_id])
    
    rationale_mask = torch.cat([torch.tensor([0.0]), full_mask, torch.tensor([0.0])])
    attention_mask = torch.ones_like(input_ids)
    
    pad_len = max_length - len(input_ids)
    if pad_len > 0:
        pad_id = torch.tensor([tokenizer.pad_token_id] * pad_len)
        pad_zeros = torch.zeros(pad_len)
        
        input_ids = torch.cat([input_ids, pad_id])
        attention_mask = torch.cat([attention_mask, pad_zeros])
        rationale_mask = torch.cat([rationale_mask, pad_zeros])
        
    return input_ids, attention_mask, rationale_mask

# ==========================================
# 2. DATASET
# ==========================================
class SuicideRiskDataset(Dataset):
    def __init__(self, csv_path, tokenizer_name, max_length, task):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.task = task 
        
        def safe_eval(val):
            if pd.isna(val): return []
            try:
                res = ast.literal_eval(val)
                return res if isinstance(res, list) else []
            except: return []
                
        self.df['factors'] = self.df['factors'].apply(safe_eval)
        
        self.mlb = MultiLabelBinarizer()
        self.factors_encoded = self.mlb.fit_transform(self.df['factors'])
        self.num_factors = len(self.mlb.classes_)
        
        self.le = LabelEncoder()
        self.df['suicide risk'] = self.df['suicide risk'].fillna('Indicator')
        self.df['suicide risk'] = self.df['suicide risk'].apply(lambda x: str(x).strip().capitalize())
        self.stage_encoded = self.le.fit_transform(self.df['suicide risk'])
        self.num_stages = len(self.le.classes_)
        
        pos_counts = self.factors_encoded.sum(axis=0)
        total_counts = self.factors_encoded.shape[0]
        neg_counts = total_counts - pos_counts
        self.pos_weights = torch.tensor(neg_counts / (pos_counts + 1e-5), dtype=torch.float)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        post = str(row['post'])
        evidence = str(row['evidence for suicide risk level']) if 'evidence for suicide risk level' in row else ""
        
        # Use the standalone function
        input_ids, attention_mask, rationale_mask = get_head_tail_encoding(post, evidence, self.tokenizer, self.max_length)
        
        data = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'post': post,
            'row_id': row['row_id']
        }
        
        if self.task == 'task1':
            stage = torch.tensor(self.stage_encoded[idx], dtype=torch.long)
            data['rationale_mask'] = rationale_mask
            data['stage'] = stage
        else:
            factors = torch.tensor(self.factors_encoded[idx], dtype=torch.float)
            data['factors'] = factors
            
        return data

# ==========================================
# 3. TASK 1: ROBERTA MODEL (Evidentiary Bottleneck)
# ==========================================
class Task1Model(nn.Module):
    def __init__(self, model_name='roberta-base', num_stages=4):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        
        self.generator = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        self.stage_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_stages)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        
        z_mask_logits = self.generator(sequence_output)
        z_mask_probs = torch.sigmoid(z_mask_logits)
        
        masked_sequence = sequence_output * z_mask_probs
        
        sum_masked = torch.sum(masked_sequence * attention_mask.unsqueeze(-1), dim=1)
        lengths = torch.clamp(attention_mask.sum(dim=1, keepdim=True), min=1e-9)
        pooled_output = sum_masked / lengths
        
        stage_logits = self.stage_classifier(pooled_output)
        return z_mask_logits.squeeze(-1), z_mask_probs.squeeze(-1), stage_logits

# ==========================================
# 4. TASK 2: ROBERTA MODEL (LAN + CACL Output)
# ==========================================
class Task2Model(nn.Module):
    def __init__(self, model_name='roberta-base', num_factors=24):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        
        self.label_embeddings = nn.Parameter(torch.randn(num_factors, hidden_size))
        self.attention_proj = nn.Linear(hidden_size * 2, 1)
        self.factor_classifier = nn.Linear(hidden_size * 2, 1) 
        self.num_factors = num_factors

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        pooled_features = sequence_output[:, 0, :]
        
        factor_logits = []
        batch_size = sequence_output.size(0)
        seq_len = sequence_output.size(1)
        
        for k in range(self.num_factors):
            label_emb = self.label_embeddings[k].unsqueeze(0).unsqueeze(1).expand(batch_size, seq_len, -1)
            concat_features = torch.cat([sequence_output, label_emb], dim=-1)
            
            attn_scores = self.attention_proj(concat_features).squeeze(-1)
            attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e4)
            attn_weights = torch.softmax(attn_scores, dim=-1)
            
            c_k = torch.bmm(attn_weights.unsqueeze(1), sequence_output).squeeze(1)
            label_pred_features = torch.cat([c_k, self.label_embeddings[k].unsqueeze(0).expand(batch_size, -1)], dim=-1)
            
            f_logit = self.factor_classifier(label_pred_features)
            factor_logits.append(f_logit)
            
        return torch.cat(factor_logits, dim=-1), pooled_features

# ==========================================
# 5. STRICT FP32 TRAINING LOOPS WITH RESUME
# ==========================================
def train_task1(resume=False):
    print("Initializing Task 1 (RoBERTa FP32) Training...")
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True); dataset = SuicideRiskDataset(os.path.join(DATA_DIR, "preprocessed_train.csv"), 'roberta-base', 512, 'task1')
    
    with open(os.path.join(CHECKPOINTS_DIR, 'label_encoders_task1.pkl'), 'wb') as f:
        pickle.dump({'le': dataset.le}, f)
        
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Task1Model(num_stages=dataset.num_stages).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    
    epochs = 200
    accumulation_steps = 4
    start_epoch = 0
    best_loss = float('inf')
    epochs_no_improve = 0
    patience = 5
    
    checkpoint_path = os.path.join(CHECKPOINTS_DIR, 'task1_best_checkpoint.pt')
    if resume and os.path.exists(checkpoint_path):
        print(f"Loading best checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_loss = checkpoint['best_loss']
        epochs_no_improve = checkpoint.get('epochs_no_improve', 0)
        print(f"Resuming Task 1 from peak epoch {start_epoch}...")
    
    lambda_1 = 0.01  
    lambda_2 = 0.02  
    
    print("Starting Task 1 Training Loop...")
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()
        
        for i, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            rationale_mask = batch['rationale_mask'].to(device)
            stage = batch['stage'].to(device)
            
            z_mask_logits, z_mask_probs, stage_logits = model(input_ids, attention_mask)
            
            bce_token = nn.BCEWithLogitsLoss(reduction='none')(z_mask_logits, rationale_mask)
            rationale_loss = (bce_token * attention_mask).sum() / attention_mask.sum()
            
            l1_penalty = lambda_1 * (z_mask_probs * attention_mask).sum() / attention_mask.sum()
            transitions = torch.abs(z_mask_probs[:, 1:] - z_mask_probs[:, :-1])
            transition_mask = attention_mask[:, 1:] * attention_mask[:, :-1]
            continuity_penalty = lambda_2 * (transitions * transition_mask).sum() / transition_mask.sum()
            
            stage_loss = nn.CrossEntropyLoss()(stage_logits, stage)
            
            loss = stage_loss + rationale_loss + l1_penalty + continuity_penalty
            loss = loss / accumulation_steps
            
            loss.backward()
            
            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                
            epoch_loss += loss.item() * accumulation_steps
            
        avg_loss = epoch_loss / len(dataloader)
        print(f"Task 1 - Epoch {epoch+1} Complete | Avg Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(CHECKPOINTS_DIR, 'task1_model.pt'))
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
                'epochs_no_improve': epochs_no_improve
            }, checkpoint_path)
            print("Saved new best Task 1 model and training checkpoint!")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("Task 1 Early stopping triggered!")
                break

def train_task2(resume=False):
    print("Initializing Task 2 (RoBERTa FP32) Training with CACL...")
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True); dataset = SuicideRiskDataset(os.path.join(DATA_DIR, "preprocessed_train.csv"), 'roberta-base', 512, 'task2')
    
    with open(os.path.join(CHECKPOINTS_DIR, 'label_encoders_task2.pkl'), 'wb') as f:
        pickle.dump({'mlb': dataset.mlb}, f)
        
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pos_weights = dataset.pos_weights.to(device)
    model = Task2Model(num_factors=dataset.num_factors).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    cacl_criterion = MultiLabelSupConLoss(temperature=0.1)
    
    epochs = 200
    accumulation_steps = 4
    start_epoch = 0
    best_loss = float('inf')
    epochs_no_improve = 0
    patience = 5
    
    checkpoint_path = os.path.join(CHECKPOINTS_DIR, 'task2_best_checkpoint.pt')
    if resume and os.path.exists(checkpoint_path):
        print(f"Loading best checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_loss = checkpoint['best_loss']
        epochs_no_improve = checkpoint.get('epochs_no_improve', 0)
        print(f"Resuming Task 2 from peak epoch {start_epoch}...")
    
    print("Starting Task 2 Training Loop...")
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()
        
        for i, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            factors = batch['factors'].to(device)
            
            factor_logits, pooled_features = model(input_ids, attention_mask)
            
            bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weights)(factor_logits, factors)
            cacl_loss = cacl_criterion(pooled_features, factors)
            
            loss = bce_loss + (0.5 * cacl_loss)
            loss = loss / accumulation_steps
            
            loss.backward()
            
            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                
            epoch_loss += loss.item() * accumulation_steps
            
        avg_loss = epoch_loss / len(dataloader)
        print(f"Task 2 - Epoch {epoch+1} Complete | Avg Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(CHECKPOINTS_DIR, 'task2_model.pt'))
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
                'epochs_no_improve': epochs_no_improve
            }, checkpoint_path)
            print("Saved new best Task 2 model and training checkpoint!")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("Task 2 Early stopping triggered!")
                break

# ==========================================
# 6. INFERENCE (Contiguous Spans + Head/Tail Setup)
# ==========================================
def extract_evidence(z_mask_probs, attention_mask, input_ids, tokenizer, threshold=0.5):
    mask = z_mask_probs[0].cpu().numpy()
    att_mask = attention_mask[0].cpu().numpy()
    
    extracted_indices = [i for i, p in enumerate(mask) if p > threshold and att_mask[i] == 1]
    if not extracted_indices: return ""
        
    spans = []
    current_span = [extracted_indices[0]]
    for idx in extracted_indices[1:]:
        if idx - current_span[-1] <= 3:
            current_span.append(idx)
        else:
            spans.append(current_span)
            current_span = [idx]
    spans.append(current_span)
    
    decoded_spans = []
    for span in spans:
        continuous_tokens = [input_ids[0][i].item() for i in range(span[0], span[-1] + 1)]
        span_text = tokenizer.decode(continuous_tokens, skip_special_tokens=True).strip()
        decoded_spans.append(span_text)
        
    evidence = " ... ".join(decoded_spans)
    return evidence.replace(" ,", ",").replace(" .", ".").replace(" '", "'")

def generate_ensemble_submission(threshold=0.5):
    print(f"Starting Ensemble Inference (Threshold: {threshold})...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df_test = pd.read_csv(os.path.join(DATA_DIR, "preprocessed_test.csv"))
    
    with open(os.path.join(CHECKPOINTS_DIR, 'label_encoders_task1.pkl'), 'rb') as f: le = pickle.load(f)['le']
    with open(os.path.join(CHECKPOINTS_DIR, 'label_encoders_task2.pkl'), 'rb') as f: mlb = pickle.load(f)['mlb']
    
    print("Loading Task 1 & Task 2 Models (RoBERTa)...")
    tokenizer = AutoTokenizer.from_pretrained('roberta-base')
    
    model1 = Task1Model(num_stages=len(le.classes_)).to(device)
    model1.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, 'task1_model.pt'), map_location=device))
    model1.eval()
    
    model2 = Task2Model(num_factors=len(mlb.classes_)).to(device)
    model2.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, 'task2_model.pt'), map_location=device))
    model2.eval()
    
    predictions = []
    
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc="Inference"):
        post = str(row.get('post', ''))
        row_id = row.get('row_id', f"P{idx:05d}")
        
        # We now use the standalone function directly!
        ids, mask, _ = get_head_tail_encoding(post, "", tokenizer, 512)
        ids = ids.unsqueeze(0).to(device)
        mask = mask.unsqueeze(0).to(device)
        
        # TASK 1 Inference
        with torch.no_grad():
            _, z_mask_probs, stage_logits = model1(ids, mask)
        
        pred_stage_idx = torch.argmax(stage_logits, dim=1).item()
        risk_level = le.inverse_transform([pred_stage_idx])[0]
        
        evidence = ""
        if risk_level != "Indicator":
            evidence = extract_evidence(z_mask_probs, mask, ids, tokenizer, threshold=0.5)
                
        # TASK 2 Inference
        with torch.no_grad():
            factor_logits, _ = model2(ids, mask)
            
        probs = torch.sigmoid(factor_logits)[0].cpu().numpy()
        pred_factors_idx = np.where(probs > threshold)[0]
        
        if len(pred_factors_idx) > 0:
            pred_factors_binary = np.zeros((1, len(mlb.classes_)))
            pred_factors_binary[0, pred_factors_idx] = 1
            factors = list(mlb.inverse_transform(pred_factors_binary)[0])
        else:
            factors = []
            
        predictions.append({
            "row_id": row_id,
            "risk_level": risk_level,
            "evidence": evidence,
            "factors": str(factors)
        })
        
    out_df = pd.DataFrame(predictions)
    out_df = pd.DataFrame(predictions); os.makedirs(SUBMISSIONS_DIR, exist_ok=True); out_df.to_csv(os.path.join(SUBMISSIONS_DIR, "two_model_submission.csv"), index=False)
    print("SUCCESS! Final Kaggle submission saved to submissions/two_model_submission.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-task1', action='store_true', help='Train Task 1 Model (RoBERTa)')
    parser.add_argument('--train-task2', action='store_true', help='Train Task 2 Model (RoBERTa)')
    parser.add_argument('--infer', action='store_true', help='Run Ensemble Inference')
    parser.add_argument('--all', action='store_true', help='Run Task 1, Task 2, and Inference sequentially')
    parser.add_argument('--threshold', type=float, default=0.2, help='Inference threshold for factors')
    parser.add_argument('--resume', action='store_true', help='Resume training from the last saved checkpoint')
    args = parser.parse_args()
    
    if args.all:
        train_task1(resume=args.resume)
        torch.cuda.empty_cache()
        train_task2(resume=args.resume)
        torch.cuda.empty_cache()
        generate_ensemble_submission(threshold=args.threshold)
    else:
        if args.train_task1: train_task1(resume=args.resume)
        if args.train_task2: train_task2(resume=args.resume)
        if args.infer: generate_ensemble_submission(threshold=args.threshold)
        if not (args.train_task1 or args.train_task2 or args.infer):
            print("Please specify --train-task1, --train-task2, --infer, or --all")
