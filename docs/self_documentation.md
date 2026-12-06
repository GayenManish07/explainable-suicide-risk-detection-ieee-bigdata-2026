# Self-Documentation & Technical Interview Prep Guide

**Project**: Explainable Suicide Risk Detection — IEEE Big Data Cup 2026 (The Hong Kong Polytechnic University)  
**Team**: Travelling Salesman  
**Hardware Constraint**: Single consumer NVIDIA RTX 4070 (8 GB VRAM)  
**Competition Context**: 55 total leaderboard submissions. Top (#1) score: `0.8254` (Subtask 1) | `0.7333` (Subtask 2) | `0.7978` (Composite). Team Travelling Salesman placed Rank #40 (`0.7275` | `0.5149` | `0.6637`) and achieved `0.7097` | `0.3832` | `0.6117` with our best fully automated local-compute hybrid ensemble.

This guide is designed as a fast-recall personal reference before technical interviews, capturing what was built, why each pivot happened, what broke, and concise explanations of every underlying ML/NLP concept.

---

## 1. Interview Elevator Pitch

### 60-Second Summary
> "At the IEEE Big Data Cup 2026 Explainable Suicide Risk Detection challenge (55 submissions), I built end-to-end NLP pipelines on a single 8 GB RTX 4070 to jointly predict 4 ordered clinical suicide risk stages, extract verbatim evidence spans (Subtask 1, 70% weight), and classify 24 heavily imbalanced risk/protective factors (Subtask 2, 30% weight). I tested 4-bit quantized 7B–8B open-weight LLMs (Qwen2.5, Qwen3 with vLLM PagedAttention, Llama-3.1, DeepSeek-R1, Mistral), FAISS and 4-bit TurboVec RAG over longitudinal user histories, and custom `roberta-base` / Longformer architectures inspired by Rationale Bottleneck Networks, Label Attention Networks (LAN), and Correlation-Aware Contrastive Learning (CACL). My core engineering insight was discovering a silent 9-class label casing bug (+3.65 pp on Subtask 1), discovering the `Indicator -> evidence="none"` convention, decoupling shared encoders to stop gradient interference, and combining high-precision `pos_weight` ML (`threshold=0.90`) with Qwen2.5 semantic predictions via set union—reaching 0.7097 on Subtask 1 and 0.6117 Composite purely on local 8 GB compute (and 0.6637 Composite with grounded frontier annotations)."

### Why This Project Stands Out in Interviews
1. **Constraint-Driven Engineering (8 GB VRAM)**: Every design choice—4-bit NF4 quantization, PagedAttention (`vLLM`), 4-bit `TurboQuantIndex`, gradient accumulation, pure FP32 vs AMP stability, Head+Tail 512-token truncation—was forced by real GPU memory ceilings.
2. **Hypothesis-Driven Iteration**: Each script directly answered a failure mode in the previous iteration (KV cache overflow -> sliding memory & RAG -> purpose-built encoders -> task decoupling -> threshold calibration -> hybrid union).
3. **Pragmatism Over Hype**: Knowing *when not to use an LLM*. On 1,635 training posts, a 125M-parameter `roberta-base` with a token-level rationale bottleneck (`0.7067`–`0.7097` Subtask 1) decisively outperformed 4-bit 7B–8B generative LLMs (`0.3975`–`0.5911`) in both accuracy and throughput.

---

## 2. Task & Dataset Quick Facts

- **Composite Formula**: `0.70 * Subtask 1 + 0.30 * Subtask 2`
- **Training Data (`data/preprocessed_train.csv`)**: 1,635 posts across 153 unique anonymized users (`anon_user_id`), ordered by `post_id`:
  - `Indicator`: 611 posts (distress/depression, no explicit suicidal content; **`evidence` MUST be `"none"` / empty**)
  - `Ideation`: 519 posts (suicidal wish/thoughts, no concrete plan; semicolon-separated verbatim spans)
  - `Behavior`: 391 posts (active planning, method-seeking, timeline, preparation)
  - `Attempt`: 114 posts (past or ongoing attempt described)
- **Test Data (`data/preprocessed_test.csv`)**: 378 posts across 36 unique anonymized users.
- **24-Factor Taxonomy (Subtask 2)**:
  - **19 Risk Factors**: `mental health issues`, `physical health/characteristic`, `substance use`, `hopelessness`, `emotion dysregulation`, `low self-esteem`, `poor school performance`, `low socio-economic status`, `interpersonal violence`, `prior self-harm or suicidal thought/attempt`, `poor social support`, `interpersonal difficulty`, `dysfunctional family`, `exposure to others' suicide`, `stressful life event`, `traumatic experience`, `cognitive deficits`, `suicide means (with access)`, `sexual orientation related issues`.
  - **5 Protective Factors**: `social support`, `coping strategy`, `psychological capital`, `sense of responsibility`, `meaning in life`.
  - **Imbalance**: Ranges from 1,608 positive training instances (`hopelessness`) down to 12 (`sexual orientation related issues`).

---

## 3. Chronological Journey: What We Built & Why

### Step A — Preprocessing & Chronology Analysis (`preprocessing/`)
- [`preprocess_text_and_token_lengths.py`](../preprocessing/preprocess_text_and_token_lengths.py): Normalized whitespace and measured token distribution against `Qwen/Qwen2.5-7B-Instruct` tokenizer to verify truncation boundaries (posts reached ~2,500 tokens at the tail).
- [`analyze_user_risk_chronology.py`](../preprocessing/analyze_user_risk_chronology.py): Grouped posts by `anon_user_id` sorted by `post_id`, proving that users transition longitudinally (e.g., `Indicator -> Ideation -> Behavior -> Attempt`) and that historical context matters when a later post omits earlier life stressors.
- [`prepare_qwen_chatml_jsonl.py`](../preprocessing/prepare_qwen_chatml_jsonl.py): Converted raw training rows into ChatML JSONL (`train.jsonl`) for supervised fine-tuning.

### Step B — Zero-Shot & Few-Shot Local Baselines (`baselines/`)
- **Why**: Test whether pretrained 7B–8B LLMs or NLI/QA DeBERTa checkpoints could solve classification + span extraction out-of-the-box without gradient updates.
- **Models & Findings**:
  - `Mistral-7B-Instruct-v0.3` (`mistral_7b_v03_fewshot.py`, 4-bit NF4): Strong Subtask 2 (`0.3191`) but weak Subtask 1 (`0.3975`), Composite `0.3740`.
  - `Qwen/Qwen2.5-7B-Instruct` (`qwen25_7b_fewshot_baseline.py`, `qwen25_7b_fewshot_preprocessed.py`, 4-bit NF4): Clean JSON adherence; Subtask 2 reached `0.3102` when paired with custom Task 1.
  - `meta-llama/Meta-Llama-3.1-8B-Instruct` (`llama31_8b_task2_binary_qa.py`): Evaluated `"Yes"` vs. `"No"` next-token logits sequentially across all 24 factors. Eliminated JSON parsing errors, but over-predicted factors heavily (`Subtask 2: 0.2474`, Composite `0.5710` paired with Longformer Task 1).
  - `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (`deepseek_r1_llama_8b_zeroshot.py`, `deepseek_r1_llama_8b_fewshot.py`, `deepseek_r1_llama_8b_task2_zeroshot.py`): Added explicit `<think>...</think>` reasoning (`temperature=0.6`), which prevented hallucinations but severely under-predicted multi-label factors (`Subtask 2: 0.2096`).
  - `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` + `deepset/deberta-v3-large-squad2` (`deberta_v3_large_zeroshot_nli_qa.py`): Zero-shot NLI entailment + extractive QA baseline.
  - Keyword Dictionary Overlap (`qwen25_7b_extract_class_keywords.py` + `qwen25_7b_keyword_overlap_inference.py`): Built a 300-post training keyword dictionary (`artifacts/class_keywords.json`) and matched extracted phrases by substring overlap.

### Step C — Handling Long Histories on 8 GB VRAM: RAG, vLLM & Multi-Agent Pipelines (`llm_pipelines/`)
- **Bottleneck**: Concatenating a user's full multi-post chronological history caused **KV Cache OOM** on 8 GB VRAM and "lost-in-the-middle" degradation.
- **Fixes Built**:
  1. **Vector DBs (`sentence-transformers/all-MiniLM-L6-v2`, 384-d)**:
     - `build_faiss_index_full_post.py`: `faiss.IndexFlatL2` on raw full posts.
     - `build_faiss_index_evidence_window.py`: Cropped indexed posts to `+-150` characters around the evidence span to slash prompt length.
     - `build_turbovec_index_evidence_window.py`: Swapped FAISS for 4-bit `TurboQuantIndex` (`turbovec`, `bit_width=4`, **8x vector memory compression** over float32).
  2. **FAISS RAG (`llama31_8b_faiss_rag.py`)**: Top-5 retrieved training cases + strict `Indicator -> "none"` formatting pushed RAG few-shot LLM performance to `Composite: 0.5230 | Subtask 1: 0.5911 | Subtask 2: 0.3641`.
  3. **Sliding Memory (`qwen25_7b_faiss_rag_sliding_memory.py`)**: Top-1 FAISS retrieval + capped 1-turn user chat history.
  4. **vLLM PagedAttention + Guided JSON (`qwen3_8b_vllm_turbovec_rag.py`)**: Used `Qwen/Qwen3-8B` (4-bit `bitsandbytes`) in `vLLM` (`max_model_len=1500`, `gpu_memory_utilization=0.75`, `enforce_eager=True`) with `StructuredOutputsParams` driven by a Pydantic `Diagnosis` enum/schema + top-2 TurboVec examples + last 3 prior posts (`120` chars each).
  5. **Iterative Failure-Feedback Prompt Optimizer (`deepseek_r1_qwen_7b_meta_prompt_optimizer.py`)**: Evaluated prompts on 5 sampled training users (`step 0: 25.53% -> step 1: 29.79% -> step 2: 23.40%`), then fed failures back to rewrite the prompt and store chronological psychological profiles (`artifacts/rlhf_optimized_prompts.json`).
  6. **Multi-Agent Architectures**:
     - `three_agent_review_board.py`: Pass 1 Lead (`Qwen/Qwen2.5-7B-Instruct`) drafts diagnosis + updates `User_*.txt` medical record -> Pass 2 Skeptic (`Meta-Llama-3.1-8B-Instruct`) writes devil's-advocate critique -> Pass 3 Senior Attending (`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`) synthesizes final JSON.
     - `cross_model_profile_evaluation_workflow.py` + `majority_vote_9pass_severity_tiebreak.py`: 9-pass cross-evaluation matrix (`3 generators x 3 profile sources`) aggregated via severity tie-breaking.
  7. **QLoRA Supervised Fine-Tuning (`custom_models/train_qwen25_7b_qlora.py`, `train_qwen25_7b_qlora_rlhf_prompt.py`)**: `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 with LoRA `r=16, alpha=32, dropout=0.05` across all 7 linear modules, `paged_adamw_8bit`, `bf16=True`, `lr=2e-4`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`.

### Step D — Purpose-Built Neural Architectures (`baselines/` & `custom_models/`)
- **Why Pivot Away from 7B–8B LLMs?** Even with RAG and QLoRA, autoregressive 7B–8B models were slow, sensitive to prompt wording, and inconsistent on 4-way clinical boundaries. We studied four papers and built custom PyTorch encoders:
  1. **Protective Factor-Aware BiLSTM (`baselines/protective_factor_aware_model.py`, `train_protective_factor_model.py`)** (Li et al., 2025): `all-mpnet-base-v2` (768-d) -> BiLSTM (`hidden=256`) + Temporal Attention + Ordinal Regression + Uncertainty-Weighted Multi-Task Loss. *Lesson*: Sentence pooling loses word-level indices, so it cannot extract verbatim Subtask 1 evidence spans.
  2. **Unified Rationale + Label-Attention RoBERTa (`custom_models/unified_roberta_rationale_lan.py`)**:
     - Token-level rationale mask `z_mask` (`Linear -> ReLU -> Linear -> Sigmoid`) supervised by character-to-token aligned evidence + L1 sparsity (`lambda_sparse=0.01`).
     - Risk stage head pooled ONLY `sequence_output * z_mask` concatenated with `factor_logits` (extractive bottleneck from Lei et al., 2016).
     - Label Attention Network (LAN) computed attention over **unmasked** `sequence_output` for 24 trainable factor embeddings (crucial fix: masking to suicidal tokens hid contextual risk factors like job loss).
     - **Bug Fix Jump**: Fixing raw casing/whitespace (`"ideation "` vs `"Ideation"`) reduced 9 accidental classes to 4, lifting Subtask 1 from `0.6702` (epoch 40/44) to `0.7067` (epoch 33, `0.5354` Composite).
     - **Task Conflict Discovery**: Adding `pos_weight = neg_counts / (pos_counts + 1e-5)` raised Subtask 2 from `0.1359` to `0.3129`, but shared-encoder gradient interference pulled Subtask 1 down from `0.7067` to `0.6477`.
  3. **Separated Two-Model Architecture (`custom_models/separated_two_model_longformer_roberta.py`)**:
     - Decoupled Task 1 (`Task1Model`) and Task 2 (`Task2Model`) into separate backbones (`roberta-base` / `allenai/longformer-base-4096`).
     - Added **Head + Tail truncation** (`255 + 255` tokens), **continuity penalty** (`lambda_2=0.02`), and **span gap smoothing** (`<=3` token gaps filled during decoding).
     - Eliminated gradient conflict -> `0.5874` Composite (`0.7051` | `0.3125`), and Longformer Task 1 reached `0.7097`.
  4. **Dual RoBERTa + CACL (`custom_models/dual_roberta_cacl.py`)**:
     - Pure **FP32** (`batch_size=4`, `accumulation_steps=4`, `lr=1e-5` Task 1 / `lr=2e-5` Task 2, `patience=5`).
     - Added `MultiLabelSupConLoss` (`temperature=0.1`, weight `0.5`) on `[CLS]` embeddings.
     - Threshold tuning on `sigmoid(factor_logits)`: `0.2 -> 0.5 -> 0.8` improved Subtask 2 from `0.2675 -> 0.3199 -> 0.3234` (`0.5837` Composite).
  5. **Cascaded Dual RoBERTa + CACL (`custom_models/cascaded_dual_roberta_cacl.py`)**:
     - Froze `Task1Model` and concatenated its 4-dim softmax risk probabilities directly into `Task2CascadedModel` (`0.5814`: `0.6953 | 0.3156`).

### Step E — Hybrid Ensembles & Frontier Annotations (`ensembles/` & `llm_pipelines/`)
- **Hybrid Union Ensemble (`ensembles/hybrid_union_ml_qwen.py`)**: Combined high-confidence ML (`pos_weight` RoBERTa at `threshold=0.90` to eliminate false positives) via **set union** with `Qwen/Qwen2.5-7B-Instruct` few-shot factors, paired with Longformer Task 1 (`0.7097`) -> **best automated local-compute score: `0.6117` Composite (`0.7097` | `0.3832`)**.
- **Frontier Grounding Discovery (`llm_pipelines/claude_grounded_annotation.py`, `claude_zeroshot_annotation.py`)**:
  - Earlier Gemini annotation (`antigravity_task1.csv`) extracted phrases for `Indicator` posts and scored `0.5989` on Subtask 1 (`0.5621` Composite).
  - Enforcing `Indicator -> evidence="none"` with Claude grounded annotation (documented as Claude Opus 4.6 in `docs/claude_annotation_methodology.md`) achieved **`0.6637` Composite (`0.7275` | `0.5149`)**, Rank #40 of 55 on the official leaderboard.

---

## 4. Key Concepts Cheat Sheet (Quick Interview Notes)

### 4-Bit NF4 Quantization & Double Quantization (`bitsandbytes`)
- **Idea**: Store frozen base weights in 4-bit NormalFloat (`nf4`), a data type information-theoretically optimal for zero-mean normally distributed neural weights, while dequantizing blocks on the fly to `bfloat16` for matrix multiplication.
- **Double Quantization**: Quantizes the 32-bit quantization scaling constants themselves to 8-bit, saving ~0.37 bits/parameter.
- **Memory Math**: A 7B model takes ~14 GB in FP16/BF16, but drops to ~4–4.5 GB in 4-bit NF4, leaving ~3.5 GB on an 8 GB RTX 4070 for activations, KV cache, or LoRA adapters.

### QLoRA (Quantized Low-Rank Adaptation)
- **Idea**: Freeze quantized base matrix $W \in \mathbb{R}^{d \times k}$ and inject trainable low-rank matrices $A \in \mathbb{R}^{r \times k}, B \in \mathbb{R}^{d \times r}$ ($r \ll \min(d, k)$):
  $$W' = W + \frac{\alpha}{r} B A$$
- **Config Used**: `r=16`, `lora_alpha=32` (scaling factor $2$), `lora_dropout=0.05`, targeting both attention (`q_proj, k_proj, v_proj, o_proj`) and MLP projections (`gate_proj, up_proj, down_proj`), paired with `paged_adamw_8bit` (offloads optimizer state spikes from VRAM to CPU RAM) and `gradient_checkpointing`.

### KV Cache & vLLM PagedAttention
- **Why KV Cache Explodes**: During autoregressive decoding, transformers cache past Key and Value tensors of shape `(layers, heads, seq_len, head_dim)` for every token. Long multi-post user histories cause linear KV growth and contiguous-memory fragmentation in standard Hugging Face `generate()`.
- **PagedAttention (`vLLM`)**: Manages KV cache in non-contiguous fixed-size virtual memory blocks (like OS virtual memory paging), cutting fragmentation to near zero and enabling continuous batching. Combined with `StructuredOutputsParams`, `vLLM` compiles our Pydantic JSON schema into token masks so invalid JSON or illegal enum labels cannot be sampled.

### 4-Bit Vector Quantization (`TurboQuantIndex` / `turbovec`) vs. FAISS
- **FAISS `IndexFlatL2`**: Exact float32 L2 search (`384 * 4 = 1,536` bytes per vector).
- **TurboVec (`bit_width=4`)**: Quantizes each dimension to 4 bits (`0.5` bytes/dim), achieving an **8x memory reduction** (`192` bytes/vector) with negligible recall loss at 1,635 vectors, plus online `.add()` indexing without k-means training.

### Extractive Rationale Bottleneck (Lei et al., 2016)
- **Architecture**: Generator $g(x)$ outputs per-token selection probability $z_t \in [0, 1]$; Classifier $f(x \odot z)$ predicts the risk stage using *only* masked token representations.
- **Regularizers**:
  - **Sparsity**: $\lambda_1 \sum_t z_t$ forces concise phrases.
  - **Continuity**: $\lambda_2 \sum_t |z_t - z_{t-1}|$ discourages fragmented single-word selections and favors contiguous phrases.
- **Difference from Original Paper**: Lei et al. trained without rationale labels via REINFORCE policy gradients; since our dataset provided ground-truth evidence spans for non-`Indicator` posts, we added direct token-level BCE supervision aligned via `encoding.char_to_token()` alongside the unsupervised sparsity/continuity penalties.

### Label-Aware Attention Network (LAN)
- **Why Mean/CLS Pooling Fails Multi-Label Tasks**: Compressing a 512-token post into a single vector forces opposing signals (e.g., hopelessness + coping strategy + substance use) to cancel out or blur together.
- **How LAN Works**: Initializes $K=24$ learnable label embeddings $l_k \in \mathbb{R}^d$. Each label embedding computes additive/projection attention over *every unmasked token representation* $h_t$, producing a label-specific document summary $c_k = \sum_t \alpha_{k,t} h_t$. Thus Factor 1 focuses on medication/therapy tokens while Factor 2 focuses on family conflict tokens in the same forward pass.

### Correlation-Aware Contrastive Learning (CACL / `MultiLabelSupConLoss`)
- **Single-Label vs. Multi-Label SupCon**: Standard Supervised Contrastive Loss requires exact label matches as positives. In 24-label classification, exact label sets almost never match.
- **CACL Formulation**: For anchor $i$ and each active label $j \in y^{(i)}$, treat every other batch sample sharing label $j$ as positive ($P_j^{(i)} = \{m \neq i \mid y_j^{(m)} = 1\}$), pull normalized `[CLS]` embeddings together scaled by temperature $\tau = 0.1$, and average across active labels:
  $$\mathcal{L}_{\text{CACL}} = \text{average over active } j \text{ of } \left(-\frac{1}{|P_j^{(i)}|} \sum_{p \in P_j^{(i)}} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{a \neq i} \exp(z_i \cdot z_a / \tau)}\right)$$
- **Trade-off**: CACL sharpens representation geometry, and combining it with high `pos_weight` polarizes predicted probabilities, making inference threshold calibration (`0.8` or `0.9` vs `0.5`) critical.

### Class Imbalance Weighting (`pos_weight`) vs. Precision Collapse
- `BCEWithLogitsLoss(pos_weight=neg/pos)` upweights rare factors (e.g., `1623 / 12 ≈ 135x` for `sexual orientation related issues`). While this eliminates all-zero collapse (`Subtask 2: 0.05 -> 0.31`), extreme weights shift uncalibrated probabilities upward across the board. Raising decision thresholds to `0.80`–`0.90` (or taking union only with high-confidence thresholds) recovers precision without losing rare-class signal.

---

## 5. Likely Technical Interview Questions & Strong Answers

1. **Q: Why did a 125M `roberta-base` model beat your 7B–8B LLMs on Subtask 1 (`0.7097` vs. `0.3975`–`0.5911`)?**
   - **A**: Subtask 1 combines constrained 4-way ordinal boundary classification with exact substring extraction. Fine-tuning `roberta-base` directly on 1,635 supervised rationale masks aligns token-level boundaries via `char_to_token` and enforces sparsity/continuity directly in the loss. By contrast, 4-bit 7B–8B LLMs in zero/few-shot mode struggled with subtle clinical definitions (`Ideation` vs `Behavior`), drifted on verbatim span boundaries, and suffered from prompt/KV constraints when posts exceeded ~1,500 tokens.

2. **Q: Why did your unified multi-task `roberta-base` lose Subtask 1 accuracy when you turned on `pos_weight` for Subtask 2?**
   - **A**: Rare factors had `neg/pos` weights exceeding 50x–135x, producing high-magnitude gradients on the shared transformer encoder that prioritized factor recall at the expense of fine-grained risk-stage boundaries (`0.7067 -> 0.6477`). Decoupling Task 1 and Task 2 into independent encoders (`separated_two_model_longformer_roberta.py` and `dual_roberta_cacl.py`) immediately restored Subtask 1 (`0.7051`–`0.7097`) while keeping Subtask 2 above `0.31`.

3. **Q: Why did early `UnifiedRationaleMultiTaskModel` miss contextual factors before your bug fix?**
   - **A**: Initially, the LAN factor head attended over the *rationale-masked* representations (`sequence_output * z_mask`). Since `z_mask` is trained solely to highlight *suicidal risk phrases* (and outputs zero for `Indicator` posts), masking blinded the factor head to non-suicidal contextual factors like `low socio-economic status`, `dysfunctional family`, or `stressful life event`. Routing LAN to unmasked `sequence_output` fixed that bottleneck.

4. **Q: Why did you choose a union ensemble at `threshold=0.90` for your best automated local score (`0.6117`)?**
   - **A**: The `pos_weight` ML classifier had high recall and strong statistical calibration on frequent/structural patterns when thresholded tightly (`0.90` filtered out low-confidence false positives), while `Qwen/Qwen2.5-7B-Instruct` captured zero/few-shot semantic cues on unseen phrasings. Taking their set union combined complementary recall without triggering the false-positive flood of a `0.5` ML threshold.

5. **Q: How would you push this pipeline from `0.6117` (local) / `0.6637` (Claude) toward the competition #1 score (`0.7978`)?**
   - **A**: Three concrete upgrades documented in [`docs/improvement_plan.md`](improvement_plan.md):
     1. **Per-Factor Validation Threshold Tuning** (instead of a global `0.5`/`0.8`/`0.9` cutoff across factors ranging from 1,608 to 12 positives, plus focal/asymmetric multi-label loss instead of raw `neg/pos` weights).
     2. **User-Level Hierarchical Encoding** (processing a user's chronological sequence of posts through a second-stage post-level BiLSTM/Transformer rather than single-post inference, which our `roberta-base` classifiers didn't yet exploit across `post_id` timelines).
     3. **Silver-Label Distillation + DeBERTa-v3-large Backbones**: Distilling high-quality frontier clinical factor rationales onto `microsoft/deberta-v3-large` with K-fold cross-validation (`153` users grouped with `StratifiedGroupKFold` so the same user never leaks across train/val folds).
