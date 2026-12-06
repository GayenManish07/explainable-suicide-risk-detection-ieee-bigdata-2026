import os
import sys

# MUST be at the very top before any transformers/torch imports
sys.modules['torchvision'] = None
sys.modules['torchaudio'] = None

import pandas as pd
import json
from turbovec import TurboQuantIndex
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel, Field
from typing import List
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_FILE = os.path.join(BASE_DIR, "data", "preprocessed_test.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "submissions", "deepseek_predictions.csv")
TV_INDEX_FILE = os.path.join(BASE_DIR, "data", "train_vectors_tv.tv")
METADATA_FILE = os.path.join(BASE_DIR, "data", "train_metadata_tv.json")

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
    "sense of responsibility", "meaning in life"
]

def load_rag_db():
    print("Loading Turbovec Index and Metadata...")
    index = TurboQuantIndex.load(TV_INDEX_FILE)
    with open(METADATA_FILE, 'r') as f:
        metadata = json.load(f)
    retriever_model = SentenceTransformer('all-MiniLM-L6-v2')
    return index, metadata, retriever_model

def get_rag_examples(post_text, index, metadata, retriever_model, top_k=2):
    emb = retriever_model.encode([post_text], convert_to_numpy=True).astype('float32')
    scores, indices = index.search(emb, k=top_k)
    
    flat_indices = np.array(indices).flatten().tolist()
    examples_str = ""
    for idx in flat_indices:
        idx = int(idx)
        if 0 <= idx < len(metadata):
            meta = metadata[metadata.keys()[idx] if isinstance(metadata, dict) else idx] if isinstance(metadata, (list, dict)) else metadata[idx]
            # Handle potential dict vs list metadata from turbovec builder
            m = metadata[str(idx)] if isinstance(metadata, dict) else metadata[idx]
            
            examples_str += f"Reference Case:\n"
            examples_str += f"Post: \"{m['post_truncated'][:200]}\"\n"
            examples_str += f"Expert Diagnosis: Risk: {m['risk_level']} | Factors: {m['factors']}\n\n"
    return examples_str

def get_history_block(history_posts):
    if not history_posts:
        return "No prior posts for this patient."
    recent = history_posts[-3:]
    return "Patient's previous posts (oldest first):\n" + "\n".join(f"  [{j+1}] {p[:120]}" for j, p in enumerate(recent))

def parse_llm_json(response_text):
    risk = "Indicator"
    evidence = ""
    valid_factors = []
    reasoning = ""
    
    if "</think>" in response_text:
        response_text = response_text.split("</think>")[-1]
    elif "</think>" in response_text.lower():
        response_text = re.split(r'(?i)</think>', response_text)[-1]
        
    try:
        json_match = re.search(r'\{.*\}', response_text.strip(), re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group(0))
        else:
            parsed = json.loads(response_text)
            
        risk_raw = parsed.get("risk_level", "Indicator").strip()
        for label in RISK_LABELS:
            if risk_raw.lower() == label.lower():
                risk = label
                break
                
        evidence = parsed.get("evidence", "")
        raw_factors = parsed.get("factors", [])
        if not isinstance(raw_factors, list):
            raw_factors = []
            
        for f in raw_factors:
            f_clean = str(f).strip().lower()
            for label in FACTOR_LABELS:
                if f_clean == label.lower():
                    valid_factors.append(label)
                    break
        reasoning = parsed.get("reasoning", "")
    except Exception:
        response_lower = response_text.lower()
        for label in RISK_LABELS:
            if label.lower() in response_lower:
                risk = label
        evidence_match = re.search(r'(?i)"evidence"\s*:\s*"([^"]+)"', response_text)
        if evidence_match:
            evidence = evidence_match.group(1)
        for label in FACTOR_LABELS:
            if label.lower() in response_lower:
                valid_factors.append(label)

    valid_factors = list(set(valid_factors))
    if risk == "Indicator":
        evidence = ""
        
    return risk, evidence, valid_factors, reasoning

def main():
    index, metadata, retriever_model = load_rag_db()
    
    print(f"Loading test dataset {TEST_FILE}...")
    df = pd.read_csv(TEST_FILE)
    df['post_id'] = pd.to_numeric(df['post_id'], errors='coerce')
    df = df.dropna(subset=['post_id'])
    df = df.sort_values(by=['anon_user_id', 'post_id'])
    
    print("Initializing Transformers DeepSeek-R1-Distill-Qwen-7B in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True
    )
    
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    # We use "auto" with an explicit VRAM budget so it doesn't crash trying to guess
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        max_memory={0: "7GB", "cpu": "12GB"}
    )
    model.eval()
        
    predictions = []
    users = df.groupby('anon_user_id')
    
    print(f"Running 4-Step inference on {len(df)} samples...")
    
    for user_id, group in tqdm(users, total=len(users), desc="Processing Users"):
        posts = group['post'].astype(str).tolist()
        row_ids = group['row_id'].tolist()
        
        history_for_step = []
        for i in range(len(posts)):
            current_post = posts[i]
            current_row_id = row_ids[i]
            
            torch.cuda.empty_cache() 
            
            # Step A: Raw History Window
            history_profile = get_history_block(history_for_step)
            
            # Step B: Retrieval from Turbovec
            rag_examples = get_rag_examples(current_post, index, metadata, retriever_model, top_k=2)
            
            # Step C: Prompt Construction
            system_instructions = f"""You are a clinical psychiatrist tracking a specific patient's social media posts over time.
Task 1: Reason about the patient's state in a paragraph of logic.
Task 2: Determine the suicide risk level exactly from {RISK_LABELS}.
Task 3: If risk is NOT Indicator, extract the exact verbatim quote from the post as evidence. If Indicator, return "none".
Task 4: Identify applicable factors from this exact list: {', '.join(FACTOR_LABELS)}

You MUST strictly output a valid JSON object in exactly this format:
{{
    "reasoning": "your chain of thought reasoning logic",
    "risk_level": "Level (must be Indicator, Ideation, Behavior, or Attempt)",
    "evidence": "the exact verbatim quote from the post (return \\\"none\\\" if Indicator)",
    "factors": ["factor1", "factor2"]
}}"""
            
            user_prompt = f"""[Expert Calibration Cases]
{rag_examples}

[Patient Profile & Current Task]
{history_profile}

Latest Post to Analyze: "{current_post}"
"""
            
            final_prompt = f"""<|im_start|>system\n{system_instructions}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"""
            
            # Step D: Generation
            inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=1500, 
                    temperature=0.1, 
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
                
            output_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
            
            risk, evidence, factors, reasoning = parse_llm_json(output_text)
                
            predictions.append({
                "row_id": current_row_id,
                "risk_level": risk,
                "evidence": evidence,
                "factors": factors
            })
            
            history_for_step.append(current_post)
            
    out_df = pd.DataFrame(predictions)
    out_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved predictions to {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
