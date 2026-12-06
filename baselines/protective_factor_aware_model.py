import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class ProtectiveFactorAwareModel(nn.Module):
    def __init__(self, sbert_dim=768, lstm_hidden=256, num_risk_factors=19, num_protective_factors=5, num_risk_levels=4):
        """
        Implementation of the architecture adapted to our flat dataset:
        "Protective Factor-Aware Dynamic Influence Learning for Suicide Risk Prediction on Social Media"
        """
        super().__init__()
        
        # 1. Temporal Context Modeling
        self.bilstm = nn.LSTM(
            input_size=sbert_dim, 
            hidden_size=lstm_hidden, 
            bidirectional=True, 
            batch_first=True
        )
        
        # Temporal Attention parameters
        self.theta = nn.Parameter(torch.tensor(1.0))
        self.mu = nn.Parameter(torch.tensor(0.1))
        self.attn_fc = nn.Linear(lstm_hidden * 2, 1)
        
        # 2. Risk and Protective Factors MLPs
        self.rf_encoder = nn.Sequential(
            nn.Linear(sbert_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.rf_classifier = nn.Linear(64, num_risk_factors)
        
        self.pf_encoder = nn.Sequential(
            nn.Linear(sbert_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.pf_classifier = nn.Linear(64, num_protective_factors)
        
        # 3. Suicide Risk Prediction
        self.sr_mlp = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128),
            nn.ReLU(),
            nn.Linear(128, num_risk_levels)
        )
        
        # 4. Joint Learning uncertainty weights
        # We only have 3 tasks now: Risk Level, Risk Factors, Protective Factors
        self.log_vars = nn.Parameter(torch.zeros(3)) 
        
        self.alpha = 1.0 # penalty parameter for ordinal regression
        
    def forward(self, post_embeddings, time_intervals):
        """
        Args:
            post_embeddings: Tensor of shape [batch_size, seq_len, sbert_dim]
            time_intervals: Tensor of shape [batch_size, seq_len] representing Delta t
        """
        # --- Sequential Post Modeling ---
        lstm_out, _ = self.bilstm(post_embeddings) # [B, T, 2*H]
        
        # --- Temporal Attention ---
        delta_t = torch.sigmoid(self.theta - self.mu * time_intervals).unsqueeze(-1) # [B, T, 1]
        attn_scores = self.attn_fc(lstm_out * delta_t) # [B, T, 1]
        attn_weights = F.softmax(attn_scores, dim=1) # [B, T, 1]
        
        u = torch.sum(lstm_out * attn_weights, dim=1) # [B, 2*H]
        
        # --- Risk and Protective Factors Learning ---
        latest_post_emb = post_embeddings[:, -1, :] 
        
        e_minus = self.rf_encoder(latest_post_emb) # [B, 64]
        y_rf_logits = self.rf_classifier(e_minus) # [B, num_risk_factors]
        
        e_plus = self.pf_encoder(latest_post_emb) # [B, 64]
        y_pf_logits = self.pf_classifier(e_plus) # [B, num_protective_factors]
        
        # --- Suicide Risk Prediction ---
        y_sr_logits = self.sr_mlp(u) # [B, num_risk_levels]
        
        return y_sr_logits, y_rf_logits, y_pf_logits, u, e_minus, e_plus

    def compute_loss(self, outputs, targets):
        y_sr_logits, y_rf_logits, y_pf_logits, u, e_minus, e_plus = outputs
        y_sr_true, y_rf_true, y_pf_true = targets
        
        # 1. Factors Loss
        L_rf = F.binary_cross_entropy_with_logits(y_rf_logits, y_rf_true)
        L_pf = F.binary_cross_entropy_with_logits(y_pf_logits, y_pf_true)
        
        # 2. Suicide Risk Loss (Ordinal Regression)
        num_classes = y_sr_logits.shape[1]
        classes = torch.arange(num_classes, device=y_sr_logits.device, dtype=torch.float)
        distances = self.alpha * torch.abs(y_sr_true.unsqueeze(1).float() - classes.unsqueeze(0))
        p_dist = F.softmax(-distances, dim=1) # [B, C]
        L_sr = -torch.mean(torch.sum(p_dist * F.log_softmax(y_sr_logits, dim=1), dim=1))
        
        # 3. Joint Learning Uncertainty Weighting
        precision_sr = torch.exp(-self.log_vars[0])
        precision_pf = torch.exp(-self.log_vars[1])
        precision_rf = torch.exp(-self.log_vars[2])
        
        L_total = (precision_sr * L_sr + 
                   precision_pf * L_pf + 
                   precision_rf * L_rf + 
                   0.5 * torch.sum(self.log_vars))
                   
        return L_total, L_sr, L_rf, L_pf

if __name__ == "__main__":
    # Test modified architecture
    batch_size = 8
    seq_len = 1
    sbert_dim = 768
    
    model = ProtectiveFactorAwareModel()
    
    dummy_embeddings = torch.randn(batch_size, seq_len, sbert_dim)
    dummy_intervals = torch.ones(batch_size, seq_len)
    
    target_sr = torch.randint(0, 4, (batch_size,))
    target_rf = torch.randint(0, 2, (batch_size, 19)).float()
    target_pf = torch.randint(0, 2, (batch_size, 5)).float()
    
    outputs = model(dummy_embeddings, dummy_intervals)
    targets = (target_sr, target_rf, target_pf)
    loss, l_sr, l_rf, l_pf = model.compute_loss(outputs, targets)
    
    print("Modified architecture works. L_total:", loss.item())