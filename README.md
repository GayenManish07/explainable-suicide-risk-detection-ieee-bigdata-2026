# Explainable Suicide Risk Detection — IEEE Big Data Cup 2026 (Team Travelling Salesman)

This repository formalizes the complete experimentation, architecture iterations, retrieval pipelines, ensembling strategies, and evaluation logs developed by **Team Travelling Salesman** for the **Explainable Suicide Risk Detection @ IEEE Big Data Cup 2026** challenge (hosted in collaboration with The Hong Kong Polytechnic University).

All local training and inference pipelines were engineered and benchmarked on a single consumer **NVIDIA RTX 4070 (8 GB VRAM)**, driving our focus on 4-bit NF4 quantization, PagedAttention (`vLLM`), 4-bit quantized vector retrieval (`TurboQuantIndex`), and parameter-efficient custom encoder architectures.

---

## Competition Results & Recognition

Across a total of **55 submissions** on the official competition leaderboard, the **#1 top submission** achieved a **Composite Score of 0.7978** (`Subtask 1: 0.8254 | Subtask 2: 0.7333`).

Team **Travelling Salesman** placed **Rank #40 out of 55** with a best evaluated **Composite Score of 0.6637** (`Subtask 1: 0.7275 | Subtask 2: 0.5149`), while our best fully automated local-compute hybrid ensemble achieved **Composite: 0.6117** (`Subtask 1: 0.7097 | Subtask 2: 0.3832`).

For a detailed technical walkthrough of all experiments, architectural trade-offs, and key ML/NLP concepts prepared for review and technical interviews, see [`docs/self_documentation.md`](docs/self_documentation.md).

### Official Leaderboard Excerpt
![IEEE Big Data Cup 2026 Leaderboard](assets/leaderboard.png)

### Certificate of Participation
![Team Travelling Salesman Certificate of Participation](assets/certificate.png)

([Original PDF Certificate](assets/Travelling%20Salesman.pdf))

---

## Problem Formulation & Dataset

The challenge evaluates longitudinal Reddit user posts across two jointly scored subtasks:

$$\text{Composite Score} = 0.70 \times \text{Subtask 1} + 0.30 \times \text{Subtask 2}$$

1. **Subtask 1 — Suicide Risk Classification & Extractive Evidence Retrieval (Weight: 70%)**
   - Classify each post into one of four ordered clinical risk stages: `Indicator`, `Ideation`, `Behavior`, or `Attempt`.
   - Extract verbatim evidence text spans from the post justifying the assigned risk stage.
   - **Critical Dataset Convention**: Posts labeled `Indicator` contain emotional distress without explicit suicidal ideation/intent and strictly require `evidence = "none"` (or empty). Extracting spans for `Indicator` posts incurs heavy evaluation penalties.

2. **Subtask 2 — Multi-Label Risk & Protective Factor Identification (Weight: 30%)**
   - Identify all applicable factors per post from a 24-category taxonomy (19 risk factors + 5 protective factors) exhibiting severe class imbalance (from `hopelessness` at 1,608 occurrences down to rare categories like `sexual orientation related issues` at 12 occurrences; see [`docs/claude_annotation_methodology.md`](docs/claude_annotation_methodology.md)).

### Dataset Summary (Local Splits)

| Split | File | Posts | Unique Users | Risk Stage Distribution |
|---|---|---:|---:|---|
| Training (cleaned) | `data/preprocessed_train.csv` | 1,635 | 153 | `Indicator`: 611, `Ideation`: 519, `Behavior`: 391, `Attempt`: 114 |
| Test / Evaluation | `data/preprocessed_test.csv` | 378 | 36 | Unlabeled competition test set (`row_id`, `anon_user_id`, `post_id`, `post`) |

*(Raw competition datasets `data/` and trained model weights `checkpoints/` are excluded from GitHub via `.gitignore`.)*

---

## Performance Comparison Table

All scores below are taken directly from evaluated leaderboard submissions logged in [`docs/score_list.txt`](docs/score_list.txt).

| Approach / Experiment | Model & Key Configuration | Composite | Subtask 1 (70%) | Subtask 2 (30%) | Script / Artifact |
|---|---|---:|---:|---:|---|
| **Claude Grounded Annotation** | Claude (documented as Claude Opus 4.6 in methodology; training-grounded, `Indicator -> "none"`) | **0.6637** | **0.7275** | 0.5149 | [`claude_grounded_annotation.py`](llm_pipelines/claude_grounded_annotation.py) |
| **Claude Zero-Shot Annotation** | Claude zero-shot (ungrounded clinical criteria, `Indicator -> "none"`) | 0.6632 | 0.7229 | **0.5239** | [`claude_zeroshot_annotation.py`](llm_pipelines/claude_zeroshot_annotation.py) |
| **Antigravity (Gemini) Task 2 + Longformer Task 1** | Gemini Task 2 annotations + Longformer Task 1 risk/evidence | 0.6396 | 0.7097 | 0.4761 | [`submissions/Travelling Salesman_antigravity_task2.csv`](submissions/Travelling%20Salesman_antigravity_task2.csv) |
| **Hybrid Union Ensemble (Best Local Compute)** | Longformer Task 1 (`0.7097`) + Union(ML `th=0.90`, `Qwen/Qwen2.5-7B-Instruct` 4-bit few-shot) | **0.6117** | **0.7097** | **0.3832** | [`hybrid_union_ml_qwen.py`](ensembles/hybrid_union_ml_qwen.py) |
| **Hybrid Union Ensemble (RoBERTa Task 1)** | Separated `roberta-base` Task 1 (`0.7051`) + Union(ML `th=0.90`, `Qwen/Qwen2.5-7B-Instruct` 4-bit few-shot) | 0.6086 | 0.7051 | 0.3832 | [`hybrid_union_ml_qwen.py`](ensembles/hybrid_union_ml_qwen.py) |
| **Bootstrapped Custom + LLM** | `unified_roberta_rationale_lan.py` Task 1 (unweighted, 33 ep) + `Qwen/Qwen2.5-7B-Instruct` few-shot Task 2 | 0.5877 | 0.7067 | 0.3102 | [`combine_custom_task1_qwen_task2.py`](ensembles/combine_custom_task1_qwen_task2.py) |
| **Separated Two-Model Architecture** | Decoupled Task 1 rationale-bottleneck (`roberta-base` / Longformer) + Task 2 `roberta-base` LAN (`pos_weight`) | 0.5874 | 0.7051 | 0.3125 | [`separated_two_model_longformer_roberta.py`](custom_models/separated_two_model_longformer_roberta.py) |
| **Dual RoBERTa + CACL (`th=0.8`)** | Dual `roberta-base` FP32 (`MultiLabelSupConLoss`, `tau=0.1`, `pos_weight`), inference threshold `0.8` | 0.5837 | 0.6953 | 0.3234 | [`dual_roberta_cacl.py`](custom_models/dual_roberta_cacl.py) |
| **Dual RoBERTa + CACL (`th=0.5`)** | Same dual `roberta-base` + CACL model at inference threshold `0.5` | 0.5827 | 0.6953 | 0.3199 | [`dual_roberta_cacl.py`](custom_models/dual_roberta_cacl.py) |
| **Cascaded Dual RoBERTa + CACL (Plan D)** | Frozen `Task1Model` (`roberta-base`) softmax priors fed into `Task2CascadedModel` (`roberta-base` + LAN + CACL) | 0.5814 | 0.6953 | 0.3156 | [`cascaded_dual_roberta_cacl.py`](custom_models/cascaded_dual_roberta_cacl.py) |
| **Llama 3.1 Binary QA (Task 2) + Longformer Task 1** | `Meta-Llama-3.1-8B-Instruct` 4-bit NF4 Yes/No logit comparison across 24 factors (over-predicted) | 0.5710 | 0.7097 | 0.2474 | [`llama31_8b_task2_binary_qa.py`](baselines/llama31_8b_task2_binary_qa.py) |
| **Dual RoBERTa + CACL (`th=0.2`)** | Same dual `roberta-base` + CACL model at inference threshold `0.2` | 0.5669 | 0.6953 | 0.2675 | [`dual_roberta_cacl.py`](custom_models/dual_roberta_cacl.py) |
| **Antigravity (Gemini) Both Tasks** | Gemini Task 1 & Task 2 annotations (extracted spans for `Indicator` posts, penalizing Subtask 1) | 0.5621 | 0.5989 | 0.4761 | [`submissions/Travelling Salesman_antigravity_both_tasks.csv`](submissions/Travelling%20Salesman_antigravity_both_tasks.csv) |
| **DeepSeek-R1 Multi-Label QA (Task 2) + Longformer Task 1** | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` 4-bit NF4 Task 2 zero-shot JSON list (under-predicted) | 0.5596 | 0.7097 | 0.2096 | [`deepseek_r1_llama_8b_task2_zeroshot.py`](baselines/deepseek_r1_llama_8b_task2_zeroshot.py) |
| **Unified RoBERTa Multi-Task (Weighted, Best Task 2)** | `roberta-base` shared encoder (`z_mask` + LAN + interactive head), BCE `pos_weight` for Task 2 | 0.5473 | 0.6477 | 0.3129 | [`unified_roberta_rationale_lan.py`](custom_models/unified_roberta_rationale_lan.py) |
| **Unified RoBERTa Multi-Task (Weighted, Epoch 20)** | Same weighted unified `roberta-base` architecture at epoch 20 | 0.5410 | 0.6585 | 0.2668 | [`submissions/weighted/`](submissions/weighted/) |
| **Unified RoBERTa Multi-Task (Weighted, Initial)** | Initial weighted `roberta-base` multi-task checkpoint | 0.5372 | 0.6477 | 0.2795 | [`submissions/weighted/`](submissions/weighted/) |
| **Unified RoBERTa Multi-Task (Unweighted, 33 Epochs)** | Fixed 9-class label casing bug; unweighted `roberta-base` joint training (`0.4/0.3/0.3` loss) | 0.5354 | 0.7067 | 0.1359 | [`submissions/Travelling Salesman_best33.csv`](submissions/Travelling%20Salesman_best33.csv) |
| **RAG Few-Shot Llama 3.1 (Plan C)** | `Meta-Llama-3.1-8B-Instruct` 4-bit NF4 + FAISS (`all-MiniLM-L6-v2`) top-5 retrieved examples | 0.5230 | 0.5911 | 0.3641 | [`llama31_8b_faiss_rag.py`](llm_pipelines/llama31_8b_faiss_rag.py) |
| **Unified RoBERTa (Raw Labels, 40 & 44 Epochs)** | Early run before label normalization (9 noisy label classes); unweighted Task 2 | 0.4855 | 0.6702 | 0.0546 | [`submissions/Travelling Salesman40.csv`](submissions/Travelling%20Salesman40.csv) |
| **Unified RoBERTa (Updated, Unweighted, 20 Epochs)** | Intermediate unweighted `roberta-base` update at epoch 20 | 0.4715 | 0.6279 | 0.1063 | [`submissions/Travelling Salesman20_updated.csv`](submissions/Travelling%20Salesman20_updated.csv) |
| **Unified RoBERTa (Raw Labels, 20 Epochs)** | Early raw-label run at epoch 20 | 0.4635 | 0.6396 | 0.0525 | [`submissions/Travelling Salesman20.csv`](submissions/Travelling%20Salesman20.csv) |
| **Unified RoBERTa (Raw Labels, 5 Epochs)** | Early raw-label run at epoch 5 | 0.4599 | 0.6339 | 0.0540 | [`submissions/Travelling Salesman5.csv`](submissions/Travelling%20Salesman5.csv) |
| **Unified RoBERTa (Raw Labels, 10 Epochs)** | Early raw-label run at epoch 10 | 0.4433 | 0.6269 | 0.0148 | [`submissions/Travelling Salesman10.csv`](submissions/Travelling%20Salesman10.csv) |
| **Custom Multi-Task Initial Run** | Initial prototype before training refinements | 0.3874 | 0.5281 | 0.0589 | [`submissions/Travelling Salesman_custom.csv`](submissions/Travelling%20Salesman_custom.csv) |
| **Mistral 7B Few-Shot (4-bit)** | `Mistral-7B-Instruct-v0.3` 4-bit NF4 few-shot JSON generation (`temperature=0.1`) | 0.3740 | 0.3975 | 0.3191 | [`mistral_7b_v03_fewshot.py`](baselines/mistral_7b_v03_fewshot.py) |

Additional implemented pipelines and exploratory variants in this repository (including QLoRA fine-tuning, zero-shot DeBERTa NLI+QA, Protective Factor-Aware BiLSTM, vLLM `Qwen3-8B` RAG, 3-agent clinical review board, 9-pass cross-model profiling, and meta-prompt optimization) are documented below along with their exact model configurations.

---

## Experimental Journey & Rationale

### Phase 1: Preprocessing, Chronology Discovery & Open-Weight LLM Baselines

- **Why we started here**: Initially, we treated each Reddit post independently using instruction-tuned open-weight LLMs quantized to 4-bit NF4 (`BitsAndBytesConfig`, double quantization, `bfloat16` compute) so 7B–8B parameter models fit inside 8 GB VRAM.
- **Data Cleaning & Tokenization (`preprocessing/preprocess_text_and_token_lengths.py`)**: Collapsed erratic whitespace across `train.csv` and `leaderboard.csv` and measured token lengths against `Qwen/Qwen2.5-7B-Instruct` to size context limits safely.
- **Chronology Analysis (`preprocessing/analyze_user_risk_chronology.py`)**: Grouping by `anon_user_id` sorted by `post_id` revealed longitudinal risk progression across multi-post users (e.g., `Indicator -> Ideation -> Behavior -> Attempt`).
- **Prompted Open-Weight LLMs Evaluated**:
  - **`Qwen/Qwen2.5-7B-Instruct`** (4-bit NF4, few-shot JSON extraction): Strong semantic factor precision (`0.3102` when paired with custom Task 1), though weak at boundary distinctions in zero/few-shot risk staging.
  - **`Mistral-7B-Instruct-v0.3`** (4-bit NF4, few-shot): Achieved `0.3191` on Subtask 2 but struggled severely on Subtask 1 (`0.3975`), pulling composite down to `0.3740`.
  - **`meta-llama/Meta-Llama-3.1-8B-Instruct`** (4-bit NF4, few-shot & 24-way binary QA): Querying `"Yes"` vs. `"No"` next-token logits sequentially per factor eliminated JSON formatting errors, but caused severe over-prediction (`0.2474` on Subtask 2).
  - **`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`** (4-bit NF4, `<think>` stripping, `temperature=0.6`): Reasoning traces helped avoid false positives, yet the model under-predicted rare factors (`0.2096` on Subtask 2).
  - **DeBERTa Zero-Shot NLI + SQuAD2 QA (`baselines/deberta_v3_large_zeroshot_nli_qa.py`)**: Evaluated zero-shot `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` for risk/factor entailment paired with `deepset/deberta-v3-large-squad2` for extractive evidence without fine-tuning.
  - **Keyword-Dictionary Overlap (`baselines/qwen25_7b_extract_class_keywords.py`, `baselines/qwen25_7b_keyword_overlap_inference.py`)**: Tested extracting verbatim clinical keywords from 300 training posts via `Qwen/Qwen2.5-7B-Instruct` and classifying test posts by substring overlap.

### Phase 2: KV Cache Bottlenecks, Vector DB RAG, vLLM PagedAttention & Agentic Workflows

- **The Problem**: Passing full chronological user histories into generative LLMs caused the KV cache to exceed 8 GB VRAM while introducing "lost-in-the-middle" degradation.
- **Vector Database Evolution (`llm_pipelines/`)**:
  - `build_faiss_index_full_post.py`: Embedded full training posts with `sentence-transformers/all-MiniLM-L6-v2` (384 dims) into `faiss.IndexFlatL2`.
  - `build_faiss_index_evidence_window.py`: Truncated indexed examples to a +/-150-character window centered on annotated evidence spans so retrieved few-shot cases stay compact and focused.
  - `build_turbovec_index_evidence_window.py`: Replaced `FAISS` with 4-bit `TurboQuantIndex` (`turbovec`, `bit_width=4`), achieving an **8x memory reduction** over float32 vectors while generating companion embeddings for t-SNE and co-occurrence analysis (`analysis/visualize_turbovec_embeddings_and_cooccurrence.py`).
- **Retrieval-Augmented & Memory-Bounded Pipelines**:
  - **RAG + `Llama-3.1-8B`** (`llm_pipelines/llama31_8b_faiss_rag.py`): Retrieved top-5 similar FAISS training cases with strict `Indicator -> "none"` enforcement, boosting LLM Subtask 2 to `0.3641` (`Composite: 0.5230`).
  - **Sliding Window Memory + Qwen2.5-7B** (`llm_pipelines/qwen25_7b_faiss_rag_sliding_memory.py`): Combined top-1 FAISS retrieval with a 1-turn sliding patient memory.
  - **vLLM PagedAttention + Structured JSON Grammar** (`llm_pipelines/qwen3_8b_vllm_turbovec_rag.py`): Ran `Qwen/Qwen3-8B` (4-bit `bitsandbytes`, `max_model_len=1500`, `gpu_memory_utilization=0.75`, `enforce_eager=True`) with `StructuredOutputsParams` backed by a Pydantic `Diagnosis` JSON schema, eliminating regex fallback parsing while injecting the last 3 prior posts (`120` chars each) and top-2 TurboVec cases.
  - **Transformers + DeepSeek-R1-Distill-Qwen-7B** (`llm_pipelines/deepseek_r1_qwen_7b_turbovec_rag.py`): Paired `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` with TurboVec top-2 retrieval and CPU offload bounds (`7GB` GPU / `12GB` CPU).
- **Meta-Prompt Optimization & Multi-Agent Debate**:
  - `deepseek_r1_qwen_7b_meta_prompt_optimizer.py`: Sampled 5 training users, evaluated failure cases across 3 steps (`0.2553 -> 0.2979 -> 0.2340` Subtask 1 accuracy), and used the resulting prompt in `deepseek_r1_qwen_7b_optimized_prompt_inference.py` and `train_qwen25_7b_qlora_rlhf_prompt.py`.
  - `three_agent_review_board.py`: Implemented a 3-pass clinical review board (Pass 1 Lead: `Qwen/Qwen2.5-7B-Instruct` -> Pass 2 Skeptic: `Meta-Llama-3.1-8B-Instruct` -> Pass 3 Senior Attending: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`), storing intermediate reasoning in `artifacts/`.
  - `cross_model_profile_evaluation_workflow.py` + `majority_vote_9pass_severity_tiebreak.py`: Cross-evaluated running patient summaries across all 3 local LLMs (`3 x 3 = 9` passes) and aggregated via majority voting with severity tie-breaking (`Attempt > Behavior > Ideation > Indicator`).
- **QLoRA Supervised Fine-Tuning (`custom_models/train_qwen25_7b_qlora.py`, `infer_qwen25_7b_qlora.py`)**: Fine-tuned `Qwen/Qwen2.5-7B-Instruct` in 4-bit NF4 via `trl.SFTTrainer` (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all linear projections `q/k/v/o/gate/up/down_proj`, `paged_adamw_8bit`, `bf16=True`, `lr=2e-4`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`).

### Phase 3: Exploratory Data Visualization & Purpose-Built Neural Architectures

Motivated by the computational overhead and multi-label instability of 7B–8B generative LLMs, we analyzed the training embedding geometry and pivoted to specialized encoder architectures inspired by three foundational papers:
- *Rationalizing Neural Predictions* (Lei et al., EMNLP 2016) — extractive rationale bottlenecks (`z_mask`) with sparsity and continuity regularizers.
- *Emotion-Cause Pair Extraction* (Xia & Ding, ACL 2019) — interactive multi-task conditioning between state classification and causal/factor extraction.
- *UCLAF: Multi-Label Text Classification with Label Attention Aware and Correlation Aware Contrastive Learning* (Zhu et al., IJCAI 2025) — Label Attention Networks (LAN) + Correlation-Aware Contrastive Loss (CACL).
- *Protective Factor-Aware Dynamic Influence Learning* (Li et al., 2025) — BiLSTM + Temporal Attention + Ordinal Regression (`baselines/protective_factor_aware_model.py`, `train_protective_factor_model.py`).

#### Training Embedding Space & Label Correlation Insights

| Embedding Space Geometry (t-SNE) | Task 2 Factor Co-Occurrence Matrix |
|---|---|
| ![Embedding Space Analysis](assets/embeddings_scatter.png) | ![Task 2 Factor Co-Occurrence Heatmap](assets/factor_cooccurrence.png) |

From these diagnostics:
1. **Risk stages overlap heavily in flat sentence-embedding space**, confirming that pooling a post into one vector (as in SBERT + BiLSTM) discards the localized phrases needed for Subtask 1 evidence retrieval.
2. **Factors exhibit strong co-occurrence clusters** (e.g., `hopelessness` co-occurring with `emotion dysregulation` 307 times, `low self-esteem` 288 times, and `poor social support` 255 times), directly motivating Label Attention Networks (LAN) and CACL.

#### Architectural Iterations (`custom_models/`)

1. **Protective Factor-Aware Baseline (`baselines/protective_factor_aware_model.py`)**: Adapted Li et al. (2025) using `sentence-transformers/all-mpnet-base-v2` (768-d) embeddings, bidirectional LSTM (`hidden=256`), temporal attention, ordinal regression distance loss, and homoscedastic uncertainty weights across 19 risk factors + 5 protective factors + 4 risk levels. Confirms the limitation that sentence-level pooling cannot extract token-level evidence spans.
2. **Unified RoBERTa Multi-Task with Rationale Bottleneck & LAN (`custom_models/unified_roberta_rationale_lan.py`)**:
   - **Encoder**: `roberta-base` (`max_length=512`, `AdamW`, `lr=2e-5`, `batch_size=16`).
   - **Evidence Bottleneck**: Token-level generator `z_mask` (`Linear -> ReLU -> Linear -> Sigmoid`) supervised against character-aligned evidence masks with L1 sparsity (`lambda_sparse=0.01`). Risk classification pools `sequence_output * z_mask` concatenated with `factor_logits`.
   - **Label Attention Network (LAN)**: 24 trainable label embeddings attend over **unmasked** `sequence_output` (crucial fix: masking text to only suicidal intent phrases blinded the factor classifier to non-suicidal contextual factors like job loss or family conflict).
   - **Joint Loss**: `0.4 * stage_loss + 0.3 * (rationale_loss + l1_penalty) + 0.3 * factor_loss`.
   - **Impact of Fixes**: Fixing the 9-class label casing bug (`strip().capitalize()`) jumped Subtask 1 from `0.6702` to `0.7067` (`0.5354` composite). Adding `pos_weight = neg_count / (pos_count + 1e-5)` lifted Subtask 2 from `0.1359` to `0.3129`, but shared-encoder gradient competition dropped Subtask 1 to `0.6477`.
3. **Separated Two-Model Architecture (`custom_models/separated_two_model_longformer_roberta.py`)**:
   - Decoupled Task 1 and Task 2 into independent encoders to eliminate gradient interference.
   - Added **Head + Tail truncation** (`255 + 255` tokens inside 512 limit) with evidence mask alignment, **continuity penalty** (`lambda_2=0.02`, penalizing `|z_t - z_{t-1}|`), and **rationale span smoothing** (bridging gaps <=3 tokens when decoding spans).
   - Result: Recovered Subtask 1 (`0.7051` RoBERTa / `0.7097` Longformer `allenai/longformer-base-4096`) while preserving Subtask 2 (`0.3125`), reaching `0.5874` composite.
4. **Dual RoBERTa + Correlation-Aware Contrastive Learning (`custom_models/dual_roberta_cacl.py`)**:
   - Trained in pure **FP32** (`batch_size=4`, `accumulation_steps=4`, `lr=1e-5` Task 1 / `lr=2e-5` Task 2, early stopping `patience=5`) with `MultiLabelSupConLoss` (`temperature=0.1`, loss = `bce_loss + 0.5 * cacl_loss`) pulling together `[CLS]` representations sharing any overlapping factor.
   - Threshold sweep showed `0.8` (`Composite: 0.5837 | Subtask 2: 0.3234`) outperformed `0.5` (`0.3199`) and `0.2` (`0.2675`) by curbing `pos_weight` false positives.
5. **Cascaded Two-Stage Fine-Tuning (`custom_models/cascaded_dual_roberta_cacl.py`)**:
   - Froze `Task1Model` (`roberta-base`) and concatenated its 4-dimensional softmax stage probabilities into `Task2CascadedModel`'s LAN classification layer alongside CACL (`0.5814` composite).

### Phase 4: Hybrid Ensembles & Grounded Clinical Annotations

- **Hybrid Union Ensemble (`ensembles/hybrid_union_ml_qwen.py`)**:
  - Paired our strongest local Task 1 backbone (`0.7097` Longformer) with a calibrated Task 2 union: taking high-confidence ML factor predictions (`threshold=0.90`, eliminating noisy low-confidence predictions caused by `pos_weight`) unified with `Qwen/Qwen2.5-7B-Instruct` few-shot predictions.
  - Achieved **Composite: 0.6117 (`Subtask 1: 0.7097 | Subtask 2: 0.3832`)** — our highest automated local-compute score.
- **Majority-Vote & Bounding-Box Evidence Ensembles (`ensembles/majority_vote_submissions_bbox_evidence.py`)**:
  - Aggregated multiple submission files via majority risk voting, `>=2` vote filtering on factors, and character bounding-box span fusion for evidence.
- **Frontier Grounded & Zero-Shot Annotation (`llm_pipelines/claude_grounded_annotation.py`, `claude_zeroshot_annotation.py`)**:
  - After identifying the `Indicator -> evidence="none"` dataset convention that had penalized Gemini's Task 1 annotation (`0.5989`), training-grounded Claude annotation (`claude_grounded_annotation.py`, documented as Claude Opus 4.6 in [`docs/claude_annotation_methodology.md`](docs/claude_annotation_methodology.md)) reached **Composite: 0.6637 (`Subtask 1: 0.7275 | Subtask 2: 0.5149`)**, and zero-shot Claude reached `0.6632` (`0.7229 | 0.5239`). *(Note: an earlier Sep 2026 script docstring had mislabeled the zero-shot compilation script as Claude 3.5 Sonnet via Anthropic API; both Python files validate and compile the offline annotation sets deterministically against `preprocessed_test.csv`.)*

---

## Model Configurations Reference

| Component | Exact Model Identifier / Configuration | Precision / Quantization | Role in Project |
|---|---|---|---|
| **RoBERTa Base** | `roberta-base` (hidden=768, max_len=512, head+tail truncation) | FP32 / AMP FP16 | Task 1 rationale-bottleneck & Task 2 LAN + CACL |
| **Longformer Base** | `allenai/longformer-base-4096` (max_len=2048/4096) | FP32 | Long-document Task 1 risk/evidence encoder |
| **DeBERTa-v3 NLI** | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | FP32 (GPU) | Zero-shot NLI risk & 24-factor baseline |
| **DeBERTa-v3 QA** | `deepset/deberta-v3-large-squad2` | FP32 (GPU) | Zero-shot extractive evidence baseline |
| **SBERT (MPNet)** | `sentence-transformers/all-mpnet-base-v2` (768-dim) | FP32 | Sentence embeddings for Protective Factor-Aware BiLSTM |
| **SBERT (MiniLM)** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) | FP32 | Embedding retriever for FAISS & TurboVec RAG indexes |
| **Qwen 2.5 7B** | `Qwen/Qwen2.5-7B-Instruct` | 4-bit NF4 (`bnb_4bit_use_double_quant=True`, `bfloat16`) + QLoRA (`r=16, alpha=32`) | Few-shot baseline, SFT fine-tuning, Hybrid Union Task 2, Lead Review Agent |
| **Qwen 3 8B** | `Qwen/Qwen3-8B` via `vLLM` (`max_model_len=1500`, `gpu_util=0.75`) | 4-bit `bitsandbytes` + `StructuredOutputsParams` | High-throughput PagedAttention + grammar-constrained RAG |
| **Llama 3.1 8B** | `meta-llama/Meta-Llama-3.1-8B-Instruct` | 4-bit NF4 (+ CPU offload cap `7GB` GPU / `12GB` CPU) | Few-shot, Binary QA Task 2, FAISS RAG, Skeptic Review Agent |
| **DeepSeek-R1 Llama 8B** | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | 4-bit NF4 (`temp=0.6`, `<think>` stripping) | Reasoning zero-shot, few-shot, Task 2 multi-label QA |
| **DeepSeek-R1 Qwen 7B** | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | 4-bit NF4 | TurboVec RAG, meta-prompt optimizer, Attending Review Agent |
| **Mistral 7B v0.3** | `Mistral-7B-Instruct-v0.3` | 4-bit NF4 | Few-shot baseline |
| **Frontier Annotators** | Claude (documented as Claude Opus 4.6) & Antigravity (Gemini) | Manual / Guided Batch Annotation | Clinical benchmark ceiling & silver-convention discovery |

---

## Repository Structure

```text
.
├── preprocessing/              # Text cleaning, token length checks, ChatML conversion, user chronology analysis
├── baselines/                  # Zero/few-shot LLMs, DeBERTa NLI+QA, keyword overlap, Protective Factor-Aware BiLSTM
├── custom_models/              # Unified, Separated, Dual-CACL, and Cascaded RoBERTa/Longformer + Qwen QLoRA scripts
├── llm_pipelines/              # FAISS/TurboVec builders, vLLM PagedAttention RAG, meta-prompt optimizer, review board, Claude scripts
├── ensembles/                  # Hybrid ML+LLM union, Task1+Task2 bootstrap, 9-pass majority vote, bbox evidence voting
├── analysis/                   # FAISS & TurboVec t-SNE + factor co-occurrence visualizations
├── artifacts/                  # Lightweight JSON prompt histories, keyword dicts, and multi-agent review profiles
├── assets/                     # Leaderboard image, certificate image/PDF, and embedding/co-occurrence figures
├── docs/                       # Evaluation score log (score_list.txt), Claude guide, improvement plan, self-documentation
├── submissions/                # Preserved prediction CSVs across all evaluated runs (including weighted/ and unweighted/)
├── data/                       # [gitignored] Raw/preprocessed CSVs, train.jsonl, FAISS/TurboVec indexes
├── checkpoints/                # [gitignored] Trained .pt checkpoints, .pkl label encoders, local HuggingFace weights
├── .gitignore                  # Tracks source, docs, images, metadata, and submission CSVs; blocks weights & raw datasets
├── LICENSE                     # MIT License (free to use with attribution)
├── requirements.txt            # Python dependencies for local ML, QLoRA, RAG, vLLM, and visualization pipelines
└── README.md
```

---

## Key Learnings

1. **Data Hygiene Before Model Complexity**: Unnormalized whitespace and capitalization in raw risk labels (`"ideation "`, `"Ideation"`, `"ideation"`) silently created a 9-class problem instead of 4. Normalizing labels with `.strip().capitalize()` immediately improved Subtask 1 from `0.6702` to `0.7067` (`+3.65 pp`).
2. **Evidence Formatting Conventions Dominate Phrase Metrics**: Every `Indicator` post in training required `evidence = "none"`. Failing to enforce this single rule dropped Subtask 1 from `0.7275` / `0.7097` down to `0.5989` even with strong frontier reasoning.
3. **Decoupling Prevents Gradient Interference**: Under `pos_weight` class weighting, a shared RoBERTa backbone suffered severe task conflict between rare-factor recall and 4-way risk staging (`0.7067 -> 0.6477` on Subtask 1). Separating Task 1 and Task 2 encoders restored Subtask 1 (`0.7051`–`0.7097`) while maintaining Subtask 2 (`0.3125`–`0.3234`).
4. **Purpose-Built Small Encoders Beat Uncalibrated 7B–8B LLMs on Constrained Hardware**: On an 8 GB RTX 4070, a 125M-parameter `roberta-base` with a token-level rationale bottleneck (`0.7067`) decisively outperformed 4-bit 7B–8B autoregressive LLMs (`0.3975`–`0.5911`) on Subtask 1 classification and verbatim evidence retrieval, with zero KV-cache memory pressure.
5. **The Multi-Label Calibration Paradox & Complementarity**: Local 7B–8B LLMs struggled with 24 interdependent labels—binary Yes/No QA (`Llama-3.1-8B`) over-predicted (`0.2474`), open-ended JSON QA (`DeepSeek-R1-Distill-Llama-8B`) under-predicted (`0.2096`), and `pos_weight` BCE over-triggered on rare labels at default `0.5` thresholds. Raising the ML threshold to `0.90` and taking its **set union** with `Qwen2.5-7B` semantic predictions achieved our strongest local Subtask 2 score (`0.3832`, `0.6117` composite).
6. **CACL Polarization & Threshold Calibration**: Adding Correlation-Aware Contrastive Loss (`MultiLabelSupConLoss`) alongside `pos_weight` pushed probability outputs toward extremes; tuning the decision threshold (`0.2 -> 0.5 -> 0.8`) yielded steady gains (`0.2675 -> 0.3199 -> 0.3234`).
7. **Bridging the Frontier Gap**: The gap between our best local ensemble (`0.6117`) and frontier reasoning (`0.6637`) came almost entirely from Subtask 2 (`0.3832` vs. `0.5149`–`0.5239`), demonstrating that nuanced clinical factor inference benefits most from broad psychiatric world knowledge or silver-label distillation rather than deeper encoder stacks alone.

---

## Acknowledgments & Gratitude

We gratefully acknowledge the creators, researchers, and organizations behind the models and tools that powered every stage of this work:

- **Open-Weight Model Creators**:
  - **Alibaba Cloud (Qwen Team)** for `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen3-8B`
  - **DeepSeek AI** for `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` and `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`
  - **Meta AI** for `meta-llama/Meta-Llama-3.1-8B-Instruct` and `roberta-base`
  - **Mistral AI** for `Mistral-7B-Instruct-v0.3`
  - **Allen Institute for AI (AI2)** for `allenai/longformer-base-4096`
  - **Microsoft, UKP Lab & Hugging Face Open-Source Contributors** for DeBERTa-v3 and Sentence-Transformers models (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `deepset/deberta-v3-large-squad2`, `sentence-transformers/all-mpnet-base-v2`, `sentence-transformers/all-MiniLM-L6-v2`)
- **Frontier Model Providers**:
  - **Anthropic** (Claude) and **Google DeepMind** (Gemini / Antigravity) for clinical reasoning benchmarks and dataset-convention analysis
- **Open-Source ML Infrastructure**:
  - PyTorch, Hugging Face (`transformers`, `peft`, `trl`, `datasets`), `bitsandbytes`, `vLLM`, `FAISS`, and `turbovec`
- **Academic & Competition References**:
  - **IEEE Big Data Cup 2026** and **The Hong Kong Polytechnic University** for organizing the Explainable Suicide Risk Detection shared task
  - Lei et al. (2016), *Rationalizing Neural Predictions*
  - Xia & Ding (2019), *Emotion-Cause Pair Extraction: A New Task to Emotion Analysis in Texts*
  - Zhu et al. (IJCAI 2025), *Multi-Label Text Classification with Label Attention Aware and Correlation Aware Contrastive Learning (UCLAF)*
  - Li et al. (2025), *Protective Factor-Aware Dynamic Influence Learning for Suicide Risk Prediction on Social Media*

A special note of gratitude goes to the **open-weight AI ecosystem**. Being able to download, quantize, inspect logits, fine-tune with QLoRA, constrain JSON grammars via `vLLM`, and stress-test full multi-agent and RAG pipelines locally on a single 8 GB RTX 4070 made every architectural insight in this repository possible.

---

## License

This repository is released under the [MIT License](LICENSE). You are free to use, modify, and distribute this code provided proper credit and the original copyright/license notice are preserved.
