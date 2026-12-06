import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"

import pandas as pd
import json
import re
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = None
import faiss
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_FILE = os.path.join(BASE_DIR, "data", "preprocessed_test.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "submissions", "rag_memory_predictions_qwen.csv")
INDEX_FILE = os.path.join(BASE_DIR, "data", "train_vectors.index")
METADATA_FILE = os.path.join(BASE_DIR, "data", "train_metadata.json")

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
    print("Loading FAISS Index and Metadata...")
    index = faiss.read_index(INDEX_FILE)
    with open(METADATA_FILE, 'r') as f:
        metadata = json.load(f)
    retriever_model = SentenceTransformer('all-MiniLM-L6-v2')
    return index, metadata, retriever_model

def get_rag_examples(post_text, index, metadata, retriever_model, top_k=1):
    emb = retriever_model.encode([post_text])
    emb = np.array(emb).astype('float32')
    distances, indices = index.search(emb, top_k)
    
    examples_str = ""
    for i, idx in enumerate(indices[0]):
        if idx < len(metadata):
            meta = metadata[idx]
            examples_str += f"Reference Case:\n"
            
            # Truncate RAG example text to save memory
            example_text = meta['post']
            if len(example_text) > 800:
                example_text = example_text[:800] + "..."
                
            examples_str += f"Post: \"{example_text}\"\n"
            examples_str += f"Expert Diagnosis: Risk: {meta['risk_level']} | Factors: {meta['factors']}\n\n"
    return examples_str

def parse_llm_json(response_text):
    risk = "Indicator"
    evidence = ""
    valid_factors = []
    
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
        
    return risk, evidence, valid_factors

def main():
    index, metadata, retriever_model = load_rag_db()
    
    print(f"Loading test dataset {TEST_FILE}...")
    df = pd.read_csv(TEST_FILE)
    df['post_id'] = pd.to_numeric(df['post_id'], errors='coerce')
    df = df.dropna(subset=['post_id'])
    df = df.sort_values(by=['anon_user_id', 'post_id'])
    
    print("Initializing Qwen2.5-7B-Instruct in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True
    )
    
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    if not hasattr(torch, "float8_e8m0fnu"):
        torch.float8_e8m0fnu = None
        
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model.eval()
    
    predictions = []
    
    system_prompt = f"""You are a clinical psychiatrist tracking a specific patient's social media posts over time.
    
Task 1: Determine the suicide risk level. Choose EXACTLY ONE from: {RISK_LABELS}
Task 2: If the risk level is NOT Indicator, extract the exact verbatim substring phrase from the post that supports the risk level. Do not extract the whole post. If Indicator, leave empty.
Task 3: Identify any applicable factors from this strict list: {', '.join(FACTOR_LABELS)}

You MUST respond with ONLY a valid JSON object matching this schema:
{{
    "risk_level": "one of the four labels",
    "evidence": "exact substring from post",
    "factors": ["factor1", "factor2"]
}}"""

    users = df.groupby('anon_user_id')
    
    print(f"Running RAG + Chronological Memory inference on {len(df)} samples...")
    
    for user_id, group in tqdm(users, total=len(users), desc="Processing Users"):
        chat_memory = [{"role": "system", "content": system_prompt}]
        
        for idx, row in group.iterrows():
            torch.cuda.empty_cache() 
            
            post_text = str(row.get('post', ''))
            if len(post_text) > 800: 
                post_text = post_text[:800] + "..."
                
            # RAG Retrieval (Limit to top-1 to save context window)
            rag_examples = get_rag_examples(post_text, index, metadata, retriever_model, top_k=1)
            
            augmented_prompt = f"""[Expert Calibration Cases]
Here is a historical reference case that is semantically similar to this patient's new post. Use it as a grading rubric:
{rag_examples}

[Current Task]
Analyze the patient's LATEST post below. Take into account their conversational history (previous posts) if applicable.
Latest Post: "{post_text}"
"""
            temp_messages = chat_memory.copy()
            temp_messages.append({"role": "user", "content": augmented_prompt})
            
            text = tokenizer.apply_chat_template(temp_messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([text], return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs, 
                    max_new_tokens=150, 
                    temperature=0.1, 
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
                
            generated_ids = generated_ids[0][len(inputs.input_ids[0]):]
            response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            risk, evidence, factors = parse_llm_json(response_text)
            
            chat_memory.append({"role": "user", "content": f'Patient Post: "{post_text}"'})
            clean_response = json.dumps({
                "risk_level": risk,
                "evidence": evidence,
                "factors": factors
            })
            chat_memory.append({"role": "assistant", "content": clean_response})
            
            # Keep system prompt + last 1 turn to strictly fit 8GB VRAM
            if len(chat_memory) > 3:
                chat_memory = [chat_memory[0]] + chat_memory[-2:]
            
            predictions.append({
                "row_id": row.get('row_id', f"P{idx:05d}"),
                "risk_level": risk,
                "evidence": evidence,
                "factors": factors
            })
            
    out_df = pd.DataFrame(predictions)
    out_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved RAG Memory predictions to {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
