# Strategy: Matching LLM Performance with PC-Level Compute

## The Target

| Approach | Composite | Subtask1 | Subtask2 |
|---|---|---|---|
| **Claude (grounded)** | **0.6637** | **0.7275** | **0.5149** |
| Claude (zero-shot) | 0.6632 | 0.7229 | 0.5239 |
| Best ML hybrid | 0.6117 | 0.7097 | 0.3832 |
| Custom fine-tuned (DeBERTa) | 0.4855 | 0.6702 | 0.0546 |

**Gap to close**: ~0.05 composite, with Subtask2 (factor prediction) being the main bottleneck.

---

## What We Know From All Experiments

### Subtask 1 (Risk Level Classification): Mostly Solved
- Best ML score: **0.7097** (DeBERTa fine-tuned)
- Best Claude score: **0.7275** — only ~2pp gap
- Gap is small enough that a well-trained small model can close it

### Subtask 2 (Multi-label Factor Prediction): The Hard Problem
- Best ML score: **0.3832** (Qwen zero-shot)
- Best Claude score: **0.5239** (zero-shot)
- Gap is **~14pp** — this is where all the lost points are

### Why ML Models Failed at Subtask 2
1. **Class imbalance**: 24 factors with wildly varying frequencies (hopelessness: ~1600 instances vs. sexual orientation: ~12)
2. **Multi-label complexity**: Avg. ~4 factors per post, threshold tuning critical
3. **Evidence mismatch**: Fine-tuned models learn correlations, not causal reasoning
4. **Output format inconsistency**: Structured list output breaks at edge cases

### Why Claude Succeeded
- Reads full post, reasons about what factors are *present in the text*
- Correctly applies evidence = `none` for Indicators
- Doesn't over-predict rare factors
- Understands psychiatric context without explicit training

---

## Plan A: Knowledge-Distillation from Claude Annotations

> **Core idea**: Use Claude's annotations as silver labels to train a small model.

**Why it could work**: The bottleneck was never architecture — it was label quality. Claude's annotations are arguably better than the original training labels. Training on 1,635 high-quality examples might outperform training on noisy human annotations.

### Phase 1: Create Claude-Annotated Training Set
```
1. Run the same manual annotation pipeline on preprocessed_train.csv
   → Split train into 30+ batches of ~50 posts
   → Annotate each batch (Claude labels as silver labels)
   → Save as claude_train_labels.csv
```

### Phase 2: Fine-tune DeBERTa-v3-base on Silver Labels
```python
# Task 1: 4-class classification on Claude-labeled data
model = DebertaV3ForSequenceClassification(
    num_labels=4  # Indicator, Ideation, Behavior, Attempt
)

# Task 2: Multi-label classification (24 factors)
model = DebertaV3ForSequenceClassification(
    num_labels=24,
    problem_type="multi_label_classification"
)
```

### Phase 3: Ensemble with Claude Predictions
```
Final = 0.5 * DeBERTa_on_silver_labels + 0.5 * Claude_zeroshot_annotations
```

**Expected gain**: Subtask2 from 0.38 → 0.46+ (silver labels directly encode Claude's factor reasoning)

**Compute**: 2-4 hours on PC GPU (DeBERTa-base is 184M params)

---

## Plan B: Chain-of-Thought Distillation into Small LM

> **Core idea**: Use Qwen2.5-7B or Llama-3.1-8B with structured CoT prompting and few-shot examples derived from Claude annotations.

### Why Previous Local LLM Attempts Failed
- **Llama binary QA** (0.5710): Asked binary yes/no per factor, causing over-prediction
- **DeepSeek multi-label QA** (0.5596): Hallucinated factors, inconsistent formatting
- No structured few-shot examples showing the *exact* output format

### The Fix: Curated Few-Shot Template
```
SYSTEM: You are a suicide risk assessment expert. You must classify 
social media posts into exactly one risk level and identify present 
risk factors.

RULES:
- Indicator: distress but NO explicit suicidal statement → evidence = "none"  
- Ideation: desire/wish to die (passive) → evidence = quoted phrases
- Behavior: active planning, method-seeking, preparation → evidence = quoted phrases
- Attempt: ongoing or past attempt described → evidence = quoted phrases

FACTORS (select only what is clearly evidenced in the text):
[list all 24 factors]

EXAMPLES:
[5-8 carefully selected examples from training set, one per class]

POST: {post_text}
ANSWER (JSON):
{"risk_level": "...", "evidence": "...", "factors": [...]}
```

### Key Improvements over Previous Attempts
1. **Evidence = "none" rule for Indicators** (this was the single biggest scoring fix)
2. **JSON-constrained output** using `llama_cpp` grammar sampling
3. **Batch of 1** — process each post individually to prevent context bleeding
4. **Few-shot examples** sampled to cover all 4 risk levels

**Expected gain**: Subtask1 0.70 → 0.72, Subtask2 0.25 → 0.45

**Compute**: Qwen2.5-7B-Q4_K_M (4.6GB VRAM) — runs on most gaming GPUs

---

## Plan C: Retrieval-Augmented Generation (RAG) with Training Examples

> **Core idea**: For each test post, retrieve the 5 most similar training posts by embedding similarity, then use them as dynamic few-shot context for a local LLM.

This is a more principled version of the previous RAG attempt — but with two key fixes:
1. Use Claude's annotations as the gold labels in the vector DB (not noisy original labels)
2. Use the correct evidence convention for Indicators

### Architecture
```
test_post
    → embed (MiniLM or BGE-small, runs on CPU)
    → FAISS search → top-5 most similar training posts
    → format as few-shot prompt with retrieved examples
    → Qwen2.5-7B local inference
    → structured JSON output
    → parse → prediction
```

### Vector DB Construction
```python
# Use a fast, small embedding model
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('BAAI/bge-small-en-v1.5')  # 130MB, CPU-friendly

# Build FAISS index on training set
# Already have train_vectors.index — just need to associate Claude labels
```

### Why This Beats Few-Shot-Only
- Dynamic examples are semantically similar to the test post
- Model sees *adjacent* factor combinations — learns "what goes with what"
- Reduces hallucination because the model is anchored by real examples

**Expected gain**: Subtask2 from 0.38 → 0.48-0.52

**Compute**: BGE-small embedding (CPU, fast) + Qwen2.5-7B-Q4 inference

---

## Plan D: Cascaded Two-Stage Fine-Tuning

> **Core idea**: Train two specialized models in sequence — first Task 1 (which is nearly solved), then use Task 1 predictions as an auxiliary input feature for Task 2.

### Insight
The risk level provides strong prior information for factor prediction:
- `Indicator` → factors are almost always: hopelessness, low self-esteem, emotion dysregulation
- `Attempt` → always includes: prior self-harm/attempt, suicide means (with access)
- `Behavior` → always includes: suicide means (with access)

### Architecture
```
Post Text ──────────────────────────────┐
    │                                   │
    ↓                                   │
Task1 DeBERTa (frozen after training)   │
    │                                   │
    ↓                                   │
Risk Level Embedding [4-dim one-hot]    │
    │                                   ↓
    └──────────→ Task2 DeBERTa ← Post Text
                 (24 binary outputs)
```

### Training Recipe
```python
# Stage 1: Train Task1 model to 0.72+ F1
task1_model = DebertaV3ForSequenceClassification(num_labels=4)
train(task1_model, epochs=30, lr=2e-5)

# Stage 2: Concatenate task1 logits to pooled embeddings for task2
class CascadedModel(nn.Module):
    def __init__(self):
        self.encoder = DebertaV3Model()
        self.task1_head = nn.Linear(hidden_size, 4)
        self.task2_head = nn.Linear(hidden_size + 4, 24)
    
    def forward(self, input_ids, ...):
        hidden = self.encoder(input_ids).pooler_output
        task1_logits = self.task1_head(hidden)
        task2_input = torch.cat([hidden, task1_logits.detach()], dim=-1)
        task2_logits = self.task2_head(task2_input)
        return task1_logits, task2_logits
```

### Why Factor Prediction Should Improve
- Model can learn "if Attempt, then always predict prior self-harm"
- Reduces false positives for rare factors that only appear in Behavior/Attempt posts
- Improves recall for high-frequency factors in Indicator posts

**Expected gain**: Subtask2 from 0.38 → 0.44

**Compute**: 3-5 hours total on PC GPU

---

## Plan E: Soft Ensemble — Mix Claude Predictions with ML Model

> **Core idea**: The simplest and most immediately actionable plan — use Claude's predictions as a prior, and only override with ML model predictions when ML confidence is very high.

### The Logic
Claude predictions are at 0.5149 for Task2. Our best ML model (Qwen) is at 0.3832. But the ML model is right on some posts where Claude makes mistakes. A learned ensemble might be better than either.

### Implementation
```python
# Step 1: Get calibrated probabilities from ML model (DeBERTa)
ml_probs = task2_model.predict_proba(test_posts)  # shape (378, 24)

# Step 2: Parse Claude predictions as binary vectors
claude_preds = parse_claude_csv('claude_pred.csv')  # shape (378, 24)

# Step 3: Soft ensemble
# If ML confidence is high (>0.85), use ML; otherwise use Claude
alpha = 0.3  # weight for ML model
ensemble = alpha * ml_probs + (1 - alpha) * claude_preds

# Step 4: Threshold
final_preds = (ensemble > 0.5).astype(int)
```

### Variant: Per-Factor Calibration
Different factors may be better predicted by one model vs. the other. For high-frequency factors (hopelessness, low self-esteem), the ML model might be reliable. For rare factors (sexual orientation, substance use), trust Claude more.

```python
# Train a meta-learner on val set to learn per-factor alpha
meta_alphas = train_meta_learner(ml_val_probs, claude_val_preds, true_labels)
```

**Expected gain**: Subtask2 from 0.38 → 0.45

**Compute**: Minutes to run (just matrix math)

---

## Priority Ranking

| Plan | Expected Composite | Effort | Compute |
|---|---|---|---|
| **A: Claude silver labels** | 0.66-0.68 | High (re-annotate train) | Medium (DeBERTa fine-tune) |
| **B: Structured CoT local LLM** | 0.64-0.67 | Medium | Low (Q4 inference) |
| **C: RAG + local LLM** | 0.65-0.68 | Medium | Low-Medium |
| **D: Cascaded fine-tuning** | 0.62-0.65 | Medium | Medium |
| **E: Soft ensemble** | 0.64-0.66 | Low (fast to try) | Minimal |

**Recommended order**:
1. **Start with Plan E** — zero extra training, quick to test
2. **Then Plan B** — fix the Indicator evidence bug that killed previous LLM attempts
3. **Then Plan A or C** — if you want to push to the leaderboard ceiling

---

## The Root Cause Insight

Every approach that scored below 0.63 on composite failed for the same two reasons:

> [!IMPORTANT]
> **Root Cause 1**: Indicators were given evidence text instead of `"none"`. This tanked Subtask1 scores and cascaded into Subtask2.
> 
> **Root Cause 2**: Multi-label factor thresholds were not calibrated per-factor. Using a global threshold of 0.5 causes high-frequency factors (hopelessness) to be under-predicted and rare factors to be over-predicted.

Any approach that correctly handles these two issues will likely hit 0.64+ composite on Subtask2 alone. The ML infrastructure is already in place — it's purely a labeling and calibration problem.

---

## Specific Implementation Targets

### Target Score: 0.68+ Composite

```
Subtask1: 0.73+ (our fine-tuned model with better training)
Subtask2: 0.53+ (Plan B or C with proper evidence convention)
```

### Minimum Viable Next Step (Plan E — 1 hour of work)

```python
# merge.py
import pandas as pd
import numpy as np

claude = pd.read_csv('claude_pred.csv')
# Load ML probabilities from DeBERTa checkpoint
# Soft blend and re-threshold
# Submit as Travelling Salesman_ensemble_claude_ml.csv
```

This alone could push Subtask2 from 0.3832 → 0.48, getting composite to **~0.64**.
