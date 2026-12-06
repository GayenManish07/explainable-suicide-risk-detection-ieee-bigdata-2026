"""
vllm_inference.py  (WSL / Linux — clean vLLM version)
════════════════════════════════════════════════════════
Full 4-step RAG pipeline using:
  • vLLM              — true PagedAttention, zero memory fragmentation
  • GuidedDecodingParams — schema-constrained JSON so the model can NEVER
                           hallucinate a wrong risk label or bracket
  • turbovec          — TurboQuant vector retrieval (replaces FAISS)
  • Qwen3-8B (4-bit)  — loaded via BitsAndBytes inside vLLM (~4.5 GB VRAM)

Pipeline per test post
──────────────────────
  A  Raw history window  – last 3 prior posts (120 chars each), no LLM call
  B  k-NN retrieval      – top-2 similar training examples from turbovec
  C  Prompt assembly     – system + RAG examples + history + current post
  D  vLLM generation     – PagedAttention + guided JSON decoding

Run from /mnt/d/coding/big_data:
    conda activate compete
    python vllm_inference.py
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"]        = "expandable_segments:True"
os.environ["VLLM_WSL2_ENABLE_PIN_MEMORY"]    = "1"  # Required for vLLM's V1 engine to allocate UVA buffers in WSL2
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # Forces single-process mode to prevent RAM Out-Of-Memory kills on 8GB WSL limit

# Make sure bitsandbytes can find libnvJitLink.so.13 from the pip package
import importlib.util
spec = importlib.util.find_spec("nvidia")
if spec and spec.submodule_search_locations:
    nvidia_dir = spec.submodule_search_locations[0]
    nvjitlink_path = os.path.join(nvidia_dir, "nvjitlink", "lib", "libnvJitLink.so.13")
    if os.path.exists(nvjitlink_path):
        import ctypes
        ctypes.CDLL(nvjitlink_path, mode=ctypes.RTLD_GLOBAL)
    else:
        print(f"WARNING: libnvJitLink.so.13 not found at {nvjitlink_path}")

import json
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List
from enum import Enum

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from sentence_transformers import SentenceTransformer
from turbovec import TurboQuantIndex
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── File paths ────────────────────────────────────────────────────────────────
TEST_FILE     = os.path.join(BASE_DIR, "data", "preprocessed_test.csv")
OUTPUT_FILE   = os.path.join(BASE_DIR, "submissions", "vllm_predictions.csv")
TV_INDEX_FILE = os.path.join(BASE_DIR, "data", "train_vectors_tv.tv")        # built by build_turbovec_index_evidence_window.py
METADATA_FILE = os.path.join(BASE_DIR, "data", "train_metadata_tv.json")

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_ID     = "Qwen/Qwen3-8B"
QUANTIZATION = "bitsandbytes"
LOAD_FORMAT  = "bitsandbytes"

# ── Pipeline constants ────────────────────────────────────────────────────────
MAX_MODEL_LEN           = 1500   # total context tokens fed to vLLM
MAX_NEW_TOKENS          = 350    # max tokens for the JSON response
HISTORY_POSTS_IN_PROMPT = 3      # raw prior posts included as context
TOP_K_RETRIEVAL         = 2      # training examples retrieved per post

# ── Label sets ────────────────────────────────────────────────────────────────
RISK_LABELS = ["Indicator", "Ideation", "Behavior", "Attempt"]

FACTOR_LABELS = [
    "mental health issues", "physical health/characteristic", "substance use",
    "hopelessness", "emotion dysregulation", "low self-esteem",
    "poor school performance", "low socio-economic status", "interpersonal violence",
    "prior self-harm or suicidal thought/attempt", "poor social support",
    "interpersonal difficulty", "dysfunctional family", "exposure to others' suicide",
    "stressful life event", "traumatic experience", "cognitive deficits",
    "suicide means (with access)", "sexual orientation related issues",
    "social support", "coping strategy", "psychological capital",
    "sense of responsibility", "meaning in life",
]

# ── Pydantic schema for guided decoding ───────────────────────────────────────
# vLLM uses this to build an xgrammar / outlines grammar that FORCES the model
# to output valid JSON whose risk_level is exactly one of the 4 RiskLevel values.
# This replaces the fragile regex post-processing we needed in the Windows version.
class RiskLevel(str, Enum):
    INDICATOR = "Indicator"
    IDEATION  = "Ideation"
    BEHAVIOR  = "Behavior"
    ATTEMPT   = "Attempt"

class Diagnosis(BaseModel):
    reasoning:  str       = Field(description="Step-by-step clinical reasoning")
    risk_level: RiskLevel = Field(description="One of: Indicator, Ideation, Behavior, Attempt")
    evidence:   str       = Field(description="Verbatim substring from post, or empty if Indicator")
    factors:    List[str] = Field(description="Applicable factors from the canonical list")


# ── RAG retrieval ─────────────────────────────────────────────────────────────
def load_rag_db():
    print("Loading turbovec index and training metadata...")
    index    = TurboQuantIndex.load(TV_INDEX_FILE)
    with open(METADATA_FILE) as f:
        metadata = json.load(f)
    retriever = SentenceTransformer("all-MiniLM-L6-v2")
    print(f"  {len(metadata)} training examples loaded.")
    return index, metadata, retriever


def get_rag_examples(post_text: str, index, metadata, retriever) -> str:
    # Embed the query — turbovec.search expects shape (n_queries, dim)
    emb = retriever.encode([post_text], convert_to_numpy=True).astype("float32")
    scores, indices = index.search(emb, k=TOP_K_RETRIEVAL)

    # indices may be shape (1, k) or (k,) depending on turbovec version
    flat_indices = np.array(indices).flatten().tolist()

    out = ""
    for idx in flat_indices:
        idx = int(idx)
        if 0 <= idx < len(metadata):
            m = metadata[idx]
            out += (
                f"Reference Case:\n"
                f"Post: \"{m['post_truncated'][:200]}\"\n"
                f"Expert Diagnosis: Risk: {m['risk_level']} | Factors: {m['factors']}\n\n"
            )
    return out


# ── Output parsing and validation ─────────────────────────────────────────────
def parse_diagnosis(text: str):
    """
    Parse the vLLM-generated JSON. With guided_decoding enabled, JSON will
    almost always be structurally valid. This function just normalises values
    and strips the Qwen3 <think>…</think> reasoning block.
    """
    # Strip Qwen3's extended thinking block
    text = re.sub(r"(?s)<think>.*?</think>", "", text).strip()

    risk, evidence, factors = "Indicator", "", []
    try:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        parsed = json.loads(m.group(0) if m else text)

        # Normalise risk_level (guided_decoding should already enforce this)
        risk_raw = str(parsed.get("risk_level", "Indicator")).strip()
        risk_map = {r.lower(): r for r in RISK_LABELS}
        risk = risk_map.get(risk_raw.lower(), "Indicator")

        evidence = str(parsed.get("evidence", "")).strip()

        # Validate and canonicalise factors
        raw_factors = parsed.get("factors", [])
        if isinstance(raw_factors, list):
            valid = {f.lower(): f for f in FACTOR_LABELS}
            seen  = set()
            for f in raw_factors:
                key = str(f).strip().lower()
                if key in valid and valid[key] not in seen:
                    factors.append(valid[key])
                    seen.add(valid[key])

    except Exception:
        # Last-resort free-text scan (should rarely trigger with guided_decoding)
        lower = text.lower()
        for label in RISK_LABELS:
            if label.lower() in lower:
                risk = label
                break
        for label in FACTOR_LABELS:
            if label.lower() in lower:
                factors.append(label)

    if risk == "Indicator":
        evidence = ""   # evidence MUST be empty for non-risk posts

    return risk, evidence, factors


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    index, metadata, retriever = load_rag_db()

    print(f"Loading test data from {TEST_FILE}...")
    df = pd.read_csv(TEST_FILE)
    df["post_id"] = pd.to_numeric(df["post_id"], errors="coerce")
    df = df.dropna(subset=["post_id"]).sort_values(["anon_user_id", "post_id"])

    # ── Pre-download Model (Forces progress bars to show in main process) ──
    print(f"Ensuring model weights are downloaded for {MODEL_ID}...")
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=MODEL_ID)

    # ── Initialise vLLM engine ─────────────────────────────────────────────
    # PagedAttention is the default KV cache manager in vLLM — it allocates
    # non-contiguous CUDA pages on demand, preventing fragmentation.
    # enforce_eager=True disables CUDA graph capture to save startup VRAM
    # on 8 GB cards; remove it once you verify the model fits comfortably.
    print(f"Initialising vLLM engine ({MODEL_ID}, quant={QUANTIZATION})...")
    llm = LLM(
        model                  = MODEL_ID,
        max_model_len          = MAX_MODEL_LEN,
        gpu_memory_utilization = 0.75,   # Reduced from 0.88 (Windows uses some VRAM for display)
        enforce_eager          = True,
        quantization           = QUANTIZATION,
        load_format            = LOAD_FORMAT,
        trust_remote_code      = True,
    )

    # Guided decoding params — the schema is compiled into a grammar that
    # constrains every token the model can output. risk_level is an enum
    # so only "Indicator" / "Ideation" / "Behavior" / "Attempt" are valid.
    guided = StructuredOutputsParams(json=Diagnosis.model_json_schema())

    params_diagnose = SamplingParams(
        temperature      = 0.1,
        max_tokens       = MAX_NEW_TOKENS,
        structured_outputs = guided,
    )

    system_instructions = (
        "You are a clinical psychiatrist tracking a specific patient's social media posts over time.\n"
        "Step 1: Reason step-by-step about the patient's current mental state.\n"
        f"Step 2: Assign a suicide risk level — EXACTLY one of {RISK_LABELS}.\n"
        "Step 3: If risk is NOT Indicator, copy the EXACT verbatim phrase from the post as evidence. "
        "If Indicator, evidence must be an empty string.\n"
        f"Step 4: List every applicable factor from this exact list:\n{', '.join(FACTOR_LABELS)}\n\n"
        "Output ONLY a JSON object — no prose, no markdown code fences."
    )

    predictions: List[dict] = []
    users = df.groupby("anon_user_id")

    print(f"Assembling prompts for {len(df)} posts across {len(users)} users...")
    
    all_prompts = []
    all_row_ids = []
    
    for user_id, group in users:
        posts   = group["post"].astype(str).tolist()
        row_ids = group["row_id"].tolist()

        history_so_far: List[str] = []

        for current_post, current_row_id in zip(posts, row_ids):

            # ── Step A: Raw history window ─────────────────────────────────
            if history_so_far:
                recent = history_so_far[-HISTORY_POSTS_IN_PROMPT:]
                history_block = (
                    "Patient's previous posts (oldest first):\n"
                    + "\n".join(f"  [{j+1}] {p[:120]}" for j, p in enumerate(recent))
                )
            else:
                history_block = "No prior posts for this patient."

            # ── Step B: k-NN retrieval from turbovec ──────────────────────
            rag_examples = get_rag_examples(current_post, index, metadata, retriever)

            # ── Step C: Assemble prompt ────────────────────────────────────
            user_prompt = (
                f"[Expert Calibration Cases]\n{rag_examples}\n"
                f"[Patient Context]\n{history_block}\n\n"
                f'Latest Post to Analyze: "{current_post[:300]}"\n'
            )
            prompt = (
                f"<|im_start|>system\n{system_instructions}<|im_end|>\n"
                f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            
            all_prompts.append(prompt)
            all_row_ids.append(current_row_id)
            history_so_far.append(current_post)

    print(f"Running continuous batching on {len(all_prompts)} prompts...")
    # ── Step D: vLLM PagedAttention + guided JSON decoding ─────────
    # Passing the entire list at once allows vLLM to heavily batch them
    outputs = llm.generate(all_prompts, params_diagnose, use_tqdm=True)

    for current_row_id, out in zip(all_row_ids, outputs):
        raw_text = out.outputs[0].text.strip()
        risk, evidence, factors = parse_diagnosis(raw_text)

        predictions.append({
            "row_id":     current_row_id,
            "risk_level": risk,
            "evidence":   evidence,
            "factors":    factors,
        })

    out_df = pd.DataFrame(predictions)
    out_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nDone! {len(out_df)} predictions saved → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
