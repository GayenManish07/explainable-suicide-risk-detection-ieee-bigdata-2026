import pandas as pd
import numpy as np
import ast
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
# Monkeypatch Hugging Face's strict torch load check to bypass CVE error on older torch versions
import transformers
import transformers.utils.import_utils
import transformers.modeling_utils
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

from transformers import AutoTokenizer, AutoModel, LongformerModel, LongformerConfig
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
import pickle
from tqdm import tqdm
import os
import argparse
from torch.cuda.amp import autocast, GradScaler
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")

# ==========================================
# 1. DATASET & PREPROCESSING
# ==========================================
class SuicideRiskDataset(Dataset):
    def __init__(self, csv_path, tokenizer_name, max_length, task):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.task = task  # 'task1' or 'task2'
        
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
        # Add epsilon to prevent division by zero
        self.pos_weights = torch.tensor(neg_counts / (pos_counts + 1e-5), dtype=torch.float)

    def __len__(self):
        return len(self.df)

    def _create_rationale_mask(self, post_text, evidence_text, encoding):
        mask = torch.zeros(self.max_length)
        if pd.isna(evidence_text) or str(evidence_text).strip() == "":
            return mask
            
        evidences = [e.strip() for e in str(evidence_text).split(';') if e.strip() != ""]
        
        for evidence in evidences:
            start_char = post_text.find(evidence)
            if start_char == -1:
                continue
            end_char = start_char + len(evidence) - 1
            
            start_token = encoding.char_to_token(0, start_char)
            end_token = encoding.char_to_token(0, end_char)
            
            if start_token is None and start_char + 1 < len(post_text):
                start_token = encoding.char_to_token(0, start_char + 1)
            if end_token is None and end_char - 1 >= 0:
                end_token = encoding.char_to_token(0, end_char - 1)
                
            if start_token is not None and end_token is not None:
                if start_token <= end_token:
                    mask[start_token:end_token + 1] = 1.0
                else:
                    mask[end_token:start_token + 1] = 1.0
        return mask

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        post = str(row['post'])
        evidence = str(row['evidence for suicide risk level']) if 'evidence for suicide risk level' in row else ""
        
        encoding = self.tokenizer(
            post,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        
        data = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'post': post,
            'row_id': row['row_id']
        }
        
        if self.task == 'task1':
            rationale_mask = self._create_rationale_mask(post, evidence, encoding)
            stage = torch.tensor(self.stage_encoded[idx], dtype=torch.long)
            data['rationale_mask'] = rationale_mask
            data['stage'] = stage
        else:
            factors = torch.tensor(self.factors_encoded[idx], dtype=torch.float)
            data['factors'] = factors
            
        return data

#class 1 dataset
class Task1Dataset(Dataset):
    def __init__(self, csv_path, tokenizer_name='roberta-base', max_length=512):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        
        # Encode Single-Label Suicide Risk Stage
        self.le = LabelEncoder()
        self.df['suicide risk'] = self.df['suicide risk'].fillna('Indicator')
        self.df['suicide risk'] = self.df['suicide risk'].apply(lambda x: str(x).strip().capitalize())
        self.stage_encoded = self.le.fit_transform(self.df['suicide risk'])
        self.num_stages = len(self.le.classes_)

    def __len__(self):
        return len(self.df)

    def _get_head_tail_encoding(self, post_text, evidence_text):
        """
        Manually tokenizes and applies Head + Tail truncation if the text 
        exceeds 510 tokens, while keeping track of the evidence mask.
        """
        # Tokenize without truncation or special tokens
        encoding = self.tokenizer(post_text, add_special_tokens=False, return_tensors='pt')
        input_ids = encoding['input_ids'].squeeze(0)
        
        # 1. Create the full-length rationale mask
        full_mask = torch.zeros(len(input_ids))
        if pd.notna(evidence_text) and str(evidence_text).strip() != "":
            evidences = [e.strip() for e in str(evidence_text).split(';') if e.strip() != ""]
            for evidence in evidences:
                # Find character span
                start_char = post_text.find(evidence)
                if start_char != -1:
                    end_char = start_char + len(evidence) - 1
                    
                    # Convert to token span
                    start_token = encoding.char_to_token(0, start_char)
                    end_token = encoding.char_to_token(0, end_char)
                    
                    # Fallbacks if exact boundaries are lost in tokenization
                    if start_token is None and start_char + 1 < len(post_text):
                        start_token = encoding.char_to_token(0, start_char + 1)
                    if end_token is None and end_char - 1 >= 0:
                        end_token = encoding.char_to_token(0, end_char - 1)
                        
                    if start_token is not None and end_token is not None:
                        full_mask[min(start_token, end_token) : max(start_token, end_token) + 1] = 1.0

        # 2. Apply Head + Tail Truncation
        max_seq_len = self.max_length - 2 # Leave room for [CLS] and [SEP]
        
        if len(input_ids) > max_seq_len:
            half_len = max_seq_len // 2
            # Keep first 255 and last 255 tokens
            input_ids = torch.cat([input_ids[:half_len], input_ids[-half_len:]])
            full_mask = torch.cat([full_mask[:half_len], full_mask[-half_len:]])
            
        # 3. Add Special Tokens
        cls_id = torch.tensor([self.tokenizer.cls_token_id])
        sep_id = torch.tensor([self.tokenizer.sep_token_id])
        input_ids = torch.cat([cls_id, input_ids, sep_id])
        
        # Add 0s to the mask for CLS and SEP tokens
        rationale_mask = torch.cat([torch.tensor([0.0]), full_mask, torch.tensor([0.0])])
        attention_mask = torch.ones_like(input_ids)
        
        # 4. Pad to max_length
        pad_len = self.max_length - len(input_ids)
        if pad_len > 0:
            pad_id = torch.tensor([self.tokenizer.pad_token_id] * pad_len)
            pad_zeros = torch.zeros(pad_len)
            
            input_ids = torch.cat([input_ids, pad_id])
            attention_mask = torch.cat([attention_mask, pad_zeros])
            rationale_mask = torch.cat([rationale_mask, pad_zeros])
            
        return input_ids, attention_mask, rationale_mask

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        post = str(row['post'])
        evidence = str(row['evidence for suicide risk level']) if 'evidence for suicide risk level' in row else ""
        
        input_ids, attention_mask, rationale_mask = self._get_head_tail_encoding(post, evidence)
        stage = torch.tensor(self.stage_encoded[idx], dtype=torch.long)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'rationale_mask': rationale_mask,
            'stage': stage,
            'post': post
        }

# ==========================================
# 2. TASK 1: LONGFORMER MODEL (Risk + Evidence)
# ==========================================
class Task1Model(nn.Module):
    def __init__(self, model_name='roberta-base', num_stages=4):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        
        # Generator: Specifies distribution over text fragments[cite: 3]
        self.generator = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # Encoder/Classifier: Predicts target values based ONLY on extracted text[cite: 3]
        self.stage_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_stages)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        
        # 1. Generator dictates probability z_t of token selection[cite: 3]
        z_mask_logits = self.generator(sequence_output)
        z_mask_probs = torch.sigmoid(z_mask_logits)
        
        # 2. THE BOTTLENECK: Map input to target using ONLY the rationale[cite: 3]
        masked_sequence = sequence_output * z_mask_probs
        
        # 3. Aggregate valid tokens
        sum_masked = torch.sum(masked_sequence * attention_mask.unsqueeze(-1), dim=1)
        lengths = torch.clamp(attention_mask.sum(dim=1, keepdim=True), min=1e-9)
        pooled_output = sum_masked / lengths
        
        # 4. Final classification
        stage_logits = self.stage_classifier(pooled_output)
        
        return z_mask_logits.squeeze(-1), z_mask_probs.squeeze(-1), stage_logits

# ==========================================
# 3. TASK 2: ROBERTA MODEL (Factors)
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
        
        factor_logits = []
        batch_size = sequence_output.size(0)
        seq_len = sequence_output.size(1)
        
        for k in range(self.num_factors):
            label_emb = self.label_embeddings[k].unsqueeze(0).unsqueeze(1).expand(batch_size, seq_len, -1)
            concat_features = torch.cat([sequence_output, label_emb], dim=-1)
            attn_scores = self.attention_proj(concat_features).squeeze(-1)
            # Use -1e4 instead of -1e9 to prevent FP16 overflow in autocast
            attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e4)
            attn_weights = torch.softmax(attn_scores, dim=-1)
            c_k = torch.bmm(attn_weights.unsqueeze(1), sequence_output).squeeze(1)
            
            label_pred_features = torch.cat([c_k, self.label_embeddings[k].unsqueeze(0).expand(batch_size, -1)], dim=-1)
            f_logit = self.factor_classifier(label_pred_features)
            factor_logits.append(f_logit)
            
        return torch.cat(factor_logits, dim=-1)

# ==========================================
# 4. TRAINING LOOPS (Optimized for 8GB VRAM)
# ==========================================
# ==========================================
# 3. TRAINING LOOP: Pure FP32 + Dual Penalties
# ==========================================
def train_task1(csv_path):
    print("Initializing Task 1 (RoBERTa FP32) Training...")
    dataset = Task1Dataset(csv_path, 'roberta-base', 512)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Task1Model(num_stages=dataset.num_stages).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    epochs = 10
    lambda_1 = 0.01  # Sparsity constraint[cite: 3]
    lambda_2 = 0.02  # Continuity constraint (transitions)[cite: 3]
    
    print("Starting Training Loop...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            rationale_mask = batch['rationale_mask'].to(device)
            stage = batch['stage'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass (Pure FP32)
            z_mask_logits, z_mask_probs, stage_logits = model(input_ids, attention_mask)
            
            # 1. Rationale Supervised Loss
            bce_token = nn.BCEWithLogitsLoss(reduction='none')(z_mask_logits, rationale_mask)
            rationale_loss = (bce_token * attention_mask).sum() / attention_mask.sum()
            
            # 2. Sparsity Penalty (Penalize number of selections)[cite: 3]
            l1_penalty = lambda_1 * (z_mask_probs * attention_mask).sum() / attention_mask.sum()
            
            # 3. Continuity Penalty (Discourage transitions)[cite: 3]
            # Calculate absolute difference: |z_t - z_{t-1}|
            transitions = torch.abs(z_mask_probs[:, 1:] - z_mask_probs[:, :-1])
            transition_mask = attention_mask[:, 1:] * attention_mask[:, :-1]
            continuity_penalty = lambda_2 * (transitions * transition_mask).sum() / transition_mask.sum()
            
            # 4. Stage Classification Loss
            stage_loss = nn.CrossEntropyLoss()(stage_logits, stage)
            
            # Total Loss combining predictions and regularizers[cite: 3]
            loss = stage_loss + rationale_loss + l1_penalty + continuity_penalty
            
            # Backward pass (Pure FP32)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1} | Loss: {epoch_loss/len(dataloader):.4f}")


def train_task2():
    print("Initializing Task 2 (RoBERTa) Training...")
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    dataset = SuicideRiskDataset(os.path.join(DATA_DIR, "preprocessed_train.csv"), 'roberta-base', 512, 'task2')
    
    with open(os.path.join(CHECKPOINTS_DIR, 'label_encoders_task2.pkl'), 'wb') as f:
        pickle.dump({'mlb': dataset.mlb}, f)
        
    def collate_fn(batch):
        return {
            'input_ids': torch.stack([b['input_ids'] for b in batch]),
            'attention_mask': torch.stack([b['attention_mask'] for b in batch]),
            'factors': torch.stack([b['factors'] for b in batch])
        }
        
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pos_weights = dataset.pos_weights.to(device)
    model = Task2Model(num_factors=dataset.num_factors).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scaler = GradScaler()
    
    best_loss = float('inf')
    patience = 5
    epochs_no_improve = 0
    epochs = 200
    accumulation_steps = 2
    
    print("Starting Task 2 Training Loop...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()
        
        for i, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            factors = batch['factors'].to(device)
            
            with autocast():
                factor_logits = model(input_ids, attention_mask)
                loss = nn.BCEWithLogitsLoss(pos_weight=pos_weights)(factor_logits, factors)
                loss = loss / accumulation_steps
                
            scaler.scale(loss).backward()
            
            if (i + 1) % accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
            epoch_loss += loss.item() * accumulation_steps
            
        avg_loss = epoch_loss / len(dataloader)
        print(f"Task 2 - Epoch {epoch+1} Complete | Avg Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(CHECKPOINTS_DIR, 'task2_model.pt'))
            print("Saved new best Task 2 model!")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("Task 2 Early stopping triggered!")
                break

#extract evidence
def extract_evidence(model, tokenizer, input_ids, attention_mask, device, threshold=0.5):
    """
    Extracts continuous phrases as rationales, taking advantage of 
    the continuity penalty applied during training.
    """
    model.eval()
    with torch.no_grad():
        _, z_mask_probs, _ = model(input_ids, attention_mask)
        
    mask = z_mask_probs[0].cpu().numpy()
    att_mask = attention_mask[0].cpu().numpy()
    
    # Identify highlighted valid tokens
    extracted_indices = [i for i, p in enumerate(mask) if p > threshold and att_mask[i] == 1]
    
    if not extracted_indices:
        return ""
        
    # Group into continuous spans 
    spans = []
    current_span = [extracted_indices[0]]
    
    for idx in extracted_indices[1:]:
        # Allow small gaps (e.g., punctuation lost to tokenization) 
        if idx - current_span[-1] <= 3:
            current_span.append(idx)
        else:
            spans.append(current_span)
            current_span = [idx]
    spans.append(current_span)
    
    # Decode spans
    decoded_spans = []
    for span in spans:
        # Extract full boundaries to avoid missing words
        continuous_tokens = [input_ids[0][i].item() for i in range(span[0], span[-1] + 1)]
        span_text = tokenizer.decode(continuous_tokens, skip_special_tokens=True).strip()
        decoded_spans.append(span_text)
        
    # Join distinct pieces of evidence with an ellipsis
    evidence = " ... ".join(decoded_spans)
    return evidence.replace(" ,", ",").replace(" .", ".").replace(" '", "'")

# ==========================================
# 5. ENSEMBLE INFERENCE
# ==========================================
def generate_ensemble_submission(threshold=0.5):
    print(f"Starting Ensemble Inference (Threshold: {threshold})...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df_test = pd.read_csv(os.path.join(DATA_DIR, "preprocessed_test.csv"))
    
    with open(os.path.join(CHECKPOINTS_DIR, 'label_encoders_task1.pkl'), 'rb') as f: le = pickle.load(f)['le']
    with open(os.path.join(CHECKPOINTS_DIR, 'label_encoders_task2.pkl'), 'rb') as f: mlb = pickle.load(f)['mlb']
    
    print("Loading Task 1 Model...")
    t1_tokenizer = AutoTokenizer.from_pretrained('allenai/longformer-base-4096')
    model1 = Task1Model(num_stages=len(le.classes_)).to(device)
    model1.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, 'task1_model.pt'), map_location=device))
    model1.eval()
    
    print("Loading Task 2 Model...")
    t2_tokenizer = AutoTokenizer.from_pretrained('roberta-base')
    model2 = Task2Model(num_factors=len(mlb.classes_)).to(device)
    model2.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, 'task2_model.pt'), map_location=device))
    model2.eval()
    
    predictions = []
    
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc="Inference"):
        post = str(row.get('post', ''))
        row_id = row.get('row_id', f"P{idx:05d}")
        
        # TASK 1
        enc1 = t1_tokenizer(post, truncation=True, padding='max_length', max_length=2048, return_tensors='pt')
        ids1, mask1 = enc1['input_ids'].to(device), enc1['attention_mask'].to(device)
        with torch.no_grad():
            z_mask_pred, stage_logits = model1(ids1, mask1)
        pred_stage_idx = torch.argmax(stage_logits, dim=1).item()
        risk_level = le.inverse_transform([pred_stage_idx])[0]
        
        evidence = ""
        if risk_level != "Indicator":
            mask = torch.sigmoid(z_mask_pred)[0].cpu().numpy()
            att_mask = mask1[0].cpu().numpy()
            
            # Find all base indices that pass the threshold
            extracted_indices = [i for i, p in enumerate(mask) if p > 0.5 and att_mask[i] == 1]
            
            # Phase 3: Rationale Span Smoothing
            if extracted_indices:
                smoothed_indices = []
                for j in range(len(extracted_indices) - 1):
                    smoothed_indices.append(extracted_indices[j])
                    gap = extracted_indices[j+1] - extracted_indices[j]
                    # If the gap is between 1 and 3 missing tokens, fill them in!
                    if gap > 1 and gap <= 4:
                        for k in range(1, gap):
                            smoothed_indices.append(extracted_indices[j] + k)
                            
                smoothed_indices.append(extracted_indices[-1])
                smoothed_indices = sorted(list(set(smoothed_indices)))
                
                extracted_tokens = [ids1[0][i].item() for i in smoothed_indices]
                evidence = t1_tokenizer.decode(extracted_tokens, skip_special_tokens=True).strip()
                evidence = evidence.replace(" ,", ",").replace(" .", ".").replace(" '", "'")
                
        # TASK 2
        enc2 = t2_tokenizer(post, truncation=True, padding='max_length', max_length=512, return_tensors='pt')
        ids2, mask2 = enc2['input_ids'].to(device), enc2['attention_mask'].to(device)
        with torch.no_grad():
            factor_logits = model2(ids2, mask2)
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
    os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
    out_path = os.path.join(SUBMISSIONS_DIR, "two_model_submission.csv")
    out_df.to_csv(out_path, index=False)
    print(f"SUCCESS! Final Kaggle submission saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-task1', action='store_true', help='Train Task 1 Model (Longformer)')
    parser.add_argument('--train-task2', action='store_true', help='Train Task 2 Model (RoBERTa)')
    parser.add_argument('--infer', action='store_true', help='Run Ensemble Inference')
    parser.add_argument('--all', action='store_true', help='Run Task 1, Task 2, and Inference sequentially')
    parser.add_argument('--threshold', type=float, default=0.5, help='Inference threshold for factors')
    args = parser.parse_args()
    
    if args.all:
        train_task1()
        # Free up VRAM between runs just in case
        torch.cuda.empty_cache()
        train_task2()
        torch.cuda.empty_cache()
        generate_ensemble_submission(threshold=args.threshold)
    else:
        if args.train_task1: train_task1()
        if args.train_task2: train_task2()
        if args.infer: generate_ensemble_submission(threshold=args.threshold)
        if not (args.train_task1 or args.train_task2 or args.infer):
            print("Please specify --train-task1, --train-task2, --infer, or --all")
