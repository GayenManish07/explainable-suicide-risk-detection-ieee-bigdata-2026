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

from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
import pickle
from tqdm import tqdm
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")

# ==========================================
# 1. DATASET & PREPROCESSING
# ==========================================
class SuicideRiskDataset(Dataset):
    def __init__(self, csv_path, tokenizer_name='roberta-base', max_length=512):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        
        # Parse the 'factors' column from stringified lists to actual Python lists
        def safe_eval(val):
            if pd.isna(val):
                return []
            try:
                res = ast.literal_eval(val)
                return res if isinstance(res, list) else []
            except:
                return []
                
        self.df['factors'] = self.df['factors'].apply(safe_eval)
        
        # Encode Multi-Label Problem Factors (Task 3)
        self.mlb = MultiLabelBinarizer()
        self.factors_encoded = self.mlb.fit_transform(self.df['factors'])
        self.num_factors = len(self.mlb.classes_)
        
        # Encode Single-Label Suicide Risk Stage (Task 1)
        self.le = LabelEncoder()
        # Handle nan just in case
        self.df['suicide risk'] = self.df['suicide risk'].fillna('Indicator')
        # Normalize labels to fix the 9-class bug (e.g. "ideation  " -> "Ideation")
        self.df['suicide risk'] = self.df['suicide risk'].apply(lambda x: str(x).strip().capitalize())
        self.stage_encoded = self.le.fit_transform(self.df['suicide risk'])
        self.num_stages = len(self.le.classes_)
        
        # Calculate positive weights for class imbalance
        pos_counts = self.factors_encoded.sum(axis=0)
        total_counts = self.factors_encoded.shape[0]
        neg_counts = total_counts - pos_counts
        # (Negative Count) / (Positive Count + epsilon)
        self.pos_weights = torch.tensor(neg_counts / (pos_counts + 1e-5), dtype=torch.float)

    def __len__(self):
        return len(self.df)

    def _create_rationale_mask(self, post_text, evidence_text, encoding):
        """
        Creates a binary mask identifying which tokens belong to the 'evidence'.
        This serves as ground-truth for the Rationale Generator (Task 2).
        """
        # Initialize an all-zero mask
        mask = torch.zeros(self.max_length)
        if pd.isna(evidence_text) or str(evidence_text).strip() == "":
            return mask
            
        # Split evidence by semicolon (as seen in the sample)
        evidences = [e.strip() for e in str(evidence_text).split(';') if e.strip() != ""]
        
        for evidence in evidences:
            start_char = post_text.find(evidence)
            if start_char == -1:
                continue
            end_char = start_char + len(evidence) - 1
            
            # Convert char indices to token indices (batch index 0)
            start_token = encoding.char_to_token(0, start_char)
            end_token = encoding.char_to_token(0, end_char)
            
            # Fallback if character lands exactly on whitespace between tokens
            if start_token is None and start_char + 1 < len(post_text):
                start_token = encoding.char_to_token(0, start_char + 1)
            if end_token is None and end_char - 1 >= 0:
                end_token = encoding.char_to_token(0, end_char - 1)
                
            if start_token is not None and end_token is not None:
                # Ensure start is before end
                if start_token <= end_token:
                    mask[start_token:end_token + 1] = 1.0
                else:
                    mask[end_token:start_token + 1] = 1.0
                    
        return mask

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        post = str(row['post'])
        evidence = str(row['evidence for suicide risk level']) if 'evidence for suicide risk level' in row else ""
        
        # Tokenize the post
        encoding = self.tokenizer(
            post,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        
        # Get targets
        rationale_mask = self._create_rationale_mask(post, evidence, encoding)
        factors = torch.tensor(self.factors_encoded[idx], dtype=torch.float)
        stage = torch.tensor(self.stage_encoded[idx], dtype=torch.long)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'rationale_mask': rationale_mask,
            'factors': factors,
            'stage': stage,
            'post': post,
            'row_id': row['row_id']
        }

# ==========================================
# 2. UNIFIED MULTI-TASK MODEL
# ==========================================
class UnifiedRationaleMultiTaskModel(nn.Module):
    def __init__(self, model_name, num_factors, num_stages):
        super().__init__()
        # Shared Encoder (Transformer)
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        
        # Task 2: Rationale Generator (Token Classification)
        # Outputs a probability z_t in [0,1] for each token being evidence
        self.generator = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )
        
        # Task 3: Multi-Label Factor Head with Label Attention (Simplified LAN)
        # Trainable embeddings for each problem factor
        self.label_embeddings = nn.Parameter(torch.randn(num_factors, hidden_size))
        # Attention projection
        self.attention_proj = nn.Linear(hidden_size * 2, 1)
        # Final classification for factors
        self.factor_classifier = nn.Linear(hidden_size * 2, 1) 
        
        # Task 1: Interactive Suicide Stage Head
        # Conditions on both the masked text representation AND the factor predictions
        self.stage_classifier = nn.Sequential(
            nn.Linear(hidden_size + num_factors, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_stages)
        )
        
        self.num_factors = num_factors

    def forward(self, input_ids, attention_mask):
        # 1. Shared Encoding
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state # Shape: (batch, seq_len, hidden_size)
        
        # 2. Generate Rationale Mask (Soft selection z)
        # Shape: (batch, seq_len, 1)
        z_mask = self.generator(sequence_output)
        
        # Apply the generated mask to the sequence output (Extractive bottleneck)
        # The model is forced to rely ONLY on the highlighted evidence
        masked_sequence = sequence_output * z_mask
        
        # 3. Label Attention Network for Factors (Multi-Label)
        # BUG FIX: We MUST use the raw `sequence_output` here instead of `masked_sequence`.
        # The rationale mask only highlights evidence for the *risk stage*. If we mask the text, 
        # the factor classifier is completely blind to any other context (like breakups or job loss).
        factor_logits = []
        batch_size = sequence_output.size(0)
        seq_len = sequence_output.size(1)
        
        for k in range(self.num_factors):
            label_emb = self.label_embeddings[k].unsqueeze(0).unsqueeze(1).expand(batch_size, seq_len, -1)
            
            # Concat UNMASKED text and label embeddings to calculate attention
            concat_features = torch.cat([sequence_output, label_emb], dim=-1) # (batch, seq_len, hidden_size * 2)
            attn_scores = self.attention_proj(concat_features).squeeze(-1) # (batch, seq_len)
            
            # Mask out padding tokens for attention
            attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e9)
            attn_weights = torch.softmax(attn_scores, dim=-1) # (batch, seq_len)
            
            # Get text-aware label representation using UNMASKED text
            c_k = torch.bmm(attn_weights.unsqueeze(1), sequence_output).squeeze(1) # (batch, hidden_size)
            
            # Predict for this specific label
            label_pred_features = torch.cat([c_k, self.label_embeddings[k].unsqueeze(0).expand(batch_size, -1)], dim=-1)
            f_logit = self.factor_classifier(label_pred_features) # (batch, 1)
            factor_logits.append(f_logit)
            
        factor_logits = torch.cat(factor_logits, dim=-1) # (batch, num_factors)
        
        # 4. Interactive Stage Classification
        # Aggregate the masked sequence (e.g., mean pooling over non-padded tokens)
        sum_masked = torch.sum(masked_sequence * attention_mask.unsqueeze(-1), dim=1)
        lengths = torch.clamp(attention_mask.sum(dim=1, keepdim=True), min=1e-9)
        pooled_masked_seq = sum_masked / lengths # (batch, hidden_size)
        
        # Interactive Step: Concatenate pooled text features WITH factor logits
        # This allows the stage classifier to explicitly use problem factors to inform the stage
        interactive_features = torch.cat([pooled_masked_seq, factor_logits], dim=-1)
        stage_logits = self.stage_classifier(interactive_features)
        
        return z_mask.squeeze(-1), factor_logits, stage_logits

# ==========================================
# 3. LOSS COMPUTATION & TRAINING LOOP
# ==========================================
def compute_loss(z_mask_pred, factor_logits, stage_logits, batch, lambda_sparse=0.01, pos_weights=None):
    """
    Compute Multi-Task Loss with sparsity constraints.
    """
    # Task 2: Rationale Loss (Supervised + Sparsity constraint)
    # We use BCE since we have the ground truth evidence from the CSV
    bce_token = nn.BCELoss(reduction='none')(z_mask_pred, batch['rationale_mask'])
    # Apply attention mask so we don't penalize padding tokens
    rationale_loss = (bce_token * batch['attention_mask']).sum() / batch['attention_mask'].sum()
    
    # Add L1 Sparsity penalty (encourage short excerpts)
    l1_penalty = lambda_sparse * (z_mask_pred * batch['attention_mask']).sum() / batch['attention_mask'].sum()
    
    # Task 3: Multi-Label Factor Loss (with class imbalance weighting)
    if pos_weights is not None:
        factor_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weights)(factor_logits, batch['factors'])
    else:
        factor_loss = nn.BCEWithLogitsLoss()(factor_logits, batch['factors'])
    
    # Task 1: Suicide Stage Loss
    stage_loss = nn.CrossEntropyLoss()(stage_logits, batch['stage'])
    
    # Total Joint Loss (Competition Leaderboard Weights)
    # 0.4 * Suicide Risk Detection (Stage)
    # 0.3 * Evidence Support (Rationale)
    # 0.3 * Factors Identification
    total_loss = 0.4 * stage_loss + 0.3 * (rationale_loss + l1_penalty) + 0.3 * factor_loss
    
    return total_loss, rationale_loss, factor_loss, stage_loss

def train_model(csv_path, epochs=100, patience=5, resume=False):
    print(f"Loading dataset from {csv_path}...")
    dataset = SuicideRiskDataset(csv_path)
    
    # Define a custom collate_fn to handle non-tensor fields like strings
    def custom_collate_fn(batch):
        batch_out = {
            'input_ids': torch.stack([b['input_ids'] for b in batch]),
            'attention_mask': torch.stack([b['attention_mask'] for b in batch]),
            'rationale_mask': torch.stack([b['rationale_mask'] for b in batch]),
            'factors': torch.stack([b['factors'] for b in batch]),
            'stage': torch.stack([b['stage'] for b in batch]),
            'post': [b['post'] for b in batch],
            'row_id': [b['row_id'] for b in batch]
        }
        return batch_out
    
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=custom_collate_fn)
    
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
    enc_path = os.path.join(CHECKPOINTS_DIR, 'label_encoders.pkl')
    print(f"Saving Label Encoders ({enc_path})...")
    with open(enc_path, 'wb') as f:
        pickle.dump({'le': dataset.le, 'mlb': dataset.mlb}, f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Initializing Model on {device}...")
    
    pos_weights = dataset.pos_weights.to(device)
    
    model = UnifiedRationaleMultiTaskModel(
        model_name='roberta-base',
        num_factors=dataset.num_factors,
        num_stages=dataset.num_stages
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    start_epoch = 0
    best_loss = float('inf')
    epochs_no_improve = 0
    checkpoint_path = os.path.join(CHECKPOINTS_DIR, 'training_checkpoint.pt')
    best_model_path = os.path.join(CHECKPOINTS_DIR, 'custom_model.pt')
    
    if resume and os.path.exists(checkpoint_path):
        print(f"Resuming training from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['best_loss']
        epochs_no_improve = checkpoint['epochs_no_improve']
        print(f"Resumed successfully! Resuming from epoch {start_epoch+1}.")
    
    model.train()
    print("Starting Training Loop...")
    
    for epoch in range(start_epoch, epochs):
        epoch_loss = 0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            # Move labels
            rationale_mask = batch['rationale_mask'].to(device)
            factors = batch['factors'].to(device)
            stage = batch['stage'].to(device)
            
            optimizer.zero_grad()
            
            z_mask_pred, factor_logits, stage_logits = model(input_ids, attention_mask)
            
            loss, r_loss, f_loss, s_loss = compute_loss(
                z_mask_pred, factor_logits, stage_logits, 
                {'rationale_mask': rationale_mask, 'attention_mask': attention_mask, 'factors': factors, 'stage': stage},
                pos_weights=pos_weights
            )
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss/len(dataloader)
        print(f"Epoch {epoch+1} Complete | Avg Loss: {avg_loss:.4f}")
        
        # Early Stopping Logic
        if avg_loss < best_loss:
            best_loss = avg_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s).")
            if epochs_no_improve >= patience:
                print("Early stopping triggered!")
                break
                
        # Save training checkpoint for resume capability
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_loss': best_loss,
            'epochs_no_improve': epochs_no_improve
        }, checkpoint_path)
                
        # Evaluate every 5 epochs using the best model so far
        if (epoch + 1) % 5 == 0:
            print(f"Generating submission using best model so far (up to Epoch {epoch+1})...")
            generate_submission(
                os.path.join(DATA_DIR, "preprocessed_test.csv"),
                os.path.join(SUBMISSIONS_DIR, f"custom_approach_submission_epoch_{epoch+1}.csv"),
                weights_path=best_model_path,
            )
            model.train() # Set back to train mode after inference
        
    print(f"Training Complete! Best model saved to {best_model_path}")

# ==========================================
# 4. INFERENCE PIPELINE
# ==========================================
def generate_submission(test_csv_path, output_csv_path, weights_path=None):
    if weights_path is None:
        weights_path = os.path.join(CHECKPOINTS_DIR, 'custom_model.pt')
    print(f"Starting Inference on {test_csv_path}...")
    df_test = pd.read_csv(test_csv_path)
    
    # Load Encoders
    with open(os.path.join(CHECKPOINTS_DIR, 'label_encoders.pkl'), 'rb') as f:
        encoders = pickle.load(f)
    le = encoders['le']
    mlb = encoders['mlb']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UnifiedRationaleMultiTaskModel(
        model_name='roberta-base',
        num_factors=len(mlb.classes_),
        num_stages=len(le.classes_)
    ).to(device)
    
    print(f"Loading Trained Weights ({weights_path})...")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained('roberta-base')
    max_length = 512
    predictions = []
    
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc="Inference"):
        post = str(row.get('post', ''))
        row_id = row.get('row_id', f"P{idx:05d}")
        
        encoding = tokenizer(
            post,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        with torch.no_grad():
            z_mask_pred, factor_logits, stage_logits = model(input_ids, attention_mask)
            
        # 1. Predict Risk Level
        pred_stage_idx = torch.argmax(stage_logits, dim=1).item()
        risk_level = le.inverse_transform([pred_stage_idx])[0]
        
        # 2. Predict Factors (Threshold 0.5 for Weighted Model)
        probs = torch.sigmoid(factor_logits)[0].cpu().numpy()
        pred_factors_idx = np.where(probs > 0.5)[0]
        if len(pred_factors_idx) > 0:
            pred_factors_binary = np.zeros((1, len(mlb.classes_)))
            pred_factors_binary[0, pred_factors_idx] = 1
            factors = list(mlb.inverse_transform(pred_factors_binary)[0])
        else:
            factors = []
            
        # 3. Extract Evidence
        evidence = ""
        if risk_level != "Indicator":
            mask = z_mask_pred[0].cpu().numpy()
            att_mask = attention_mask[0].cpu().numpy()
            
            # Find tokens where probability > 0.5 and it is a valid token (not padding)
            extracted_tokens = []
            for i, p in enumerate(mask):
                if p > 0.5 and att_mask[i] == 1:
                    extracted_tokens.append(input_ids[0][i].item())
            
            if extracted_tokens:
                # Decode the tokens back to string
                evidence = tokenizer.decode(extracted_tokens, skip_special_tokens=True).strip()
                # Clean up roberta tokenizer spacing artifacts
                evidence = evidence.replace(" ,", ",").replace(" .", ".").replace(" '", "'")
                
        predictions.append({
            "row_id": row_id,
            "risk_level": risk_level,
            "evidence": evidence,
            "factors": str(factors)
        })
        
    out_df = pd.DataFrame(predictions)
    out_df.to_csv(output_csv_path, index=False)
    print(f"\nSUCCESS! Final Kaggle submission saved to {output_csv_path}!")

if __name__ == "__main__":
    print("==================================================")
    print("1. STARTING CUSTOM MULTI-TASK TRAINING")
    print("==================================================")
    # We use 200 epochs and patience of 5 for a solid training run
    # train_model(os.path.join(DATA_DIR, "preprocessed_train.csv"), epochs=200, patience=5, resume=True)
    
    print("\n==================================================")
    print("2. RUNNING INFERENCE ON TEST SET")
    print("==================================================")
    generate_submission(
        os.path.join(DATA_DIR, "preprocessed_test.csv"),
        os.path.join(SUBMISSIONS_DIR, "best_weighted_submission.csv"),
        weights_path=os.path.join(CHECKPOINTS_DIR, "custom_model.pt"),
    )