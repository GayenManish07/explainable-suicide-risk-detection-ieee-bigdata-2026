import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import json
import re
import torch
import faiss
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_FILE = os.path.join(BASE_DIR, "data", "preprocessed_test.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "submissions", "Travelling_Salesman_rag_llama.csv")
INDEX_FILE = os.path.join(BASE_DIR, "data", "train_vectors.index")
METADATA_FILE = os.path.join(BASE_DIR, "data", "train_metadata.json")
MODEL_ID = os.path.join(BASE_DIR, "checkpoints", "llama_3_1_8b_local")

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

def get_rag_examples(post_text, index, metadata, retriever_model, top_k=5):
    emb = retriever_model.encode([post_text])
    emb = np.array(emb).astype('float32')
    distances, indices = index.search(emb, top_k)
    
    examples_str = ""
    for i, idx in enumerate(indices[0]):
        if idx < len(metadata):
            meta = metadata[idx]
            examples_str += f"Example {i+1}:\n"
            
            example_text = meta['post']
            if len(example_text) > 600:
                example_text = example_text[:600] + "..."
                
            risk = meta['risk_level']
            factors = list(set(meta['factors']))  # Deduplicate
            evidence = meta.get('evidence', '')
            
            # ENFORCE THE CRITICAL RULE
            if risk == "Indicator":
                evidence = "none"
            
            examples_str += f"POST: \"{example_text}\"\n"
            ans = json.dumps({"risk_level": risk, "evidence": evidence, "factors": factors})
            examples_str += f"ANSWER (JSON): {ans}\n\n"
    return examples_str

def parse_llm_json(response_text):
    risk = "Indicator"
    evidence = "none"
    valid_factors = []
        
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
                
        evidence = parsed.get("evidence", "none")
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
    
    # ENFORCE THE CRITICAL RULE ON OUTPUT
    if risk == "Indicator":
        evidence = "none"
    elif evidence.lower() == "none" and risk != "Indicator":
        # Fallback if model puts none for Ideation/Behavior
        evidence = "post" 
        
    return risk, evidence, valid_factors

def main():
    index, metadata, retriever_model = load_rag_db()
    
    print(f"Loading test dataset {TEST_FILE}...")
    df = pd.read_csv(TEST_FILE)
    
    print(f"Initializing {MODEL_ID} in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model.eval()
    
    predictions = []
    
    system_prompt = f"""You are a suicide risk assessment expert. You must classify social media posts into exactly one risk level and identify present risk factors.

RULES:
- Indicator: distress but NO explicit suicidal statement -> evidence = "none"
- Ideation: desire/wish to die (passive) -> evidence = quoted phrases
- Behavior: active planning, method-seeking, preparation -> evidence = quoted phrases
- Attempt: ongoing or past attempt described -> evidence = quoted phrases

FACTORS (select only what is clearly evidenced in the text):
{', '.join(FACTOR_LABELS)}

You MUST respond with ONLY a valid JSON object matching this schema:
{{
    "risk_level": "one of the four labels",
    "evidence": "exact substring from post (or 'none' if Indicator)",
    "factors": ["factor1", "factor2"]
}}"""

    print(f"Running RAG + LLM inference on {len(df)} samples...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing Posts"):
        post_text = str(row.get('post', ''))
        row_id = row.get('row_id', f"P{idx:05d}")
        
        # Avoid OOM on long posts
        if len(post_text) > 800:
            post_text = post_text[:800] + "..."
            
        # RAG Retrieval
        rag_examples = get_rag_examples(post_text, index, metadata, retriever_model, top_k=5)
        
        user_prompt = f"""EXAMPLES OF CORRECT ASSESSMENTS:
{rag_examples}

POST: "{post_text}"
ANSWER (JSON):"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
        
        predictions.append({
            "row_id": row_id,
            "risk_level": risk,
            "evidence": evidence,
            "factors": factors
        })
            
    out_df = pd.DataFrame(predictions)
    out_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved RAG Memory predictions to {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
