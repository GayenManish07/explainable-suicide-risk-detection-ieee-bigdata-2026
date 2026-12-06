import os
import sys

# MUST be at the very top before any transformers/torch imports
sys.modules['torchvision'] = None
sys.modules['torchaudio'] = None

import pandas as pd
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re
import gc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------- CONFIGURATION -----------------
TEST_FILE = os.path.join(BASE_DIR, "data", "preprocessed_test.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "submissions", "rlhf_final_submission.csv")
MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

RISK_LABELS = ["Indicator", "Ideation", "Behavior", "Attempt"]
FACTOR_LABELS = [
    "mental health issues", "hopelessness", "substance use", "emotion dysregulation", "low self-esteem",
    "poor school performance", "low socio-economic status", "interpersonal violence",
    "prior self-harm or suicidal thought/attempt", "poor social support",
    "interpersonal difficulty", "dysfunctional family", "exposure to others' suicide",
    "stressful life event", "traumatic experience", "cognitive deficits",
    "suicide means (with access)", "sexual orientation related issues",
    "social support", "coping strategy", "psychological capital",
    "sense of responsibility", "meaning in life"
]

# ----------------- UTILS -----------------

def parse_llm_json(response_text):
    valid_factors = []
    risk = "Indicator"
    evidence = ""
    reasoning = ""
    updated_profile = ""
    
    if "</think>" in response_text:
        response_text = response_text.split("</think>")[-1]
        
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
        if evidence.lower() == "none" or evidence.lower() == "null":
            evidence = ""
            
        updated_profile = parsed.get("updated_profile", "")
        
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
            if evidence.lower() == "none": evidence = ""
        for label in FACTOR_LABELS:
            if label.lower() in response_lower:
                valid_factors.append(label)
        profile_match = re.search(r'(?i)"updated_profile"\s*:\s*"([^"]+)"', response_text)
        if profile_match:
            updated_profile = profile_match.group(1)

    valid_factors = list(set(valid_factors))
    if risk == "Indicator":
        evidence = ""
        
    return risk, evidence, valid_factors, reasoning, updated_profile

def get_best_prompt():
    prompts_path = os.path.join(BASE_DIR, "artifacts", "rlhf_optimized_prompts.json")
    try:
        with open(prompts_path, "r") as f:
            prompts = json.load(f)
            
        # Sort by accuracy descending and pick the top one
        best = max(prompts, key=lambda x: x['accuracy'])
        print(f"\n[+] Loaded Best Optimized Prompt (Score: {best['accuracy']*100:.2f}%) from Step {best['step']}")
        return best['prompt']
    except FileNotFoundError:
        print(f"\n[-] Error: {prompts_path} not found! You must finish running the optimizer first.")
        sys.exit(1)

def main():
    best_prompt = get_best_prompt()
    
    print(f"Loading {TEST_FILE}...")
    df = pd.read_csv(TEST_FILE)
    df['post_id'] = pd.to_numeric(df['post_id'], errors='coerce')
    df = df.dropna(subset=['post_id'])
    
    print(f"\n[+] Initializing {MODEL_ID} in 4-bit...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        max_memory={0: "7GB", "cpu": "12GB"}
    )
    model.eval()
    
    users = df.groupby('anon_user_id')
    final_predictions = []
    
    print(f"\n=== Running Zero-Shot RLHF Inference ===")
    for user_id, group in tqdm(users, total=len(users), desc="Processing Patients"):
        group = group.sort_values(by='post_id')
        user_posts = group.to_dict('records')
        
        past_profile = "No history available. This is the first post."
        
        for post_row in user_posts:
            current_post = str(post_row.get('post', ''))
            current_row_id = post_row['row_id']
            
            user_prompt = f'''[Patient's Past Psychological Profile]
{past_profile}

Latest Post to Analyze: "{current_post}"'''

            messages = [
                {"role": "system", "content": best_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            try:
                final_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                final_prompt = f"<|im_start|>system\n{best_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            
            inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=1500, temperature=0.1, do_sample=True, pad_token_id=tokenizer.eos_token_id)
            
            output_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
            risk, evidence, factors, reasoning, new_profile = parse_llm_json(output_text)
            
            if new_profile.strip():
                past_profile = new_profile
                
            final_predictions.append({
                "row_id": current_row_id,
                "risk_level": risk,
                "evidence": evidence,
                "factors": str(factors)
            })
            
    out_df = pd.DataFrame(final_predictions)
    out_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSUCCESS: RLHF Test set predictions saved to {OUTPUT_FILE}!")
    
if __name__ == "__main__":
    main()
