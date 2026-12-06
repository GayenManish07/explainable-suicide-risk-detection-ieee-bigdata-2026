import os
import pandas as pd
import json
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import gc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Use the preprocessed datasets
TEST_FILE = os.path.join(BASE_DIR, "data", "preprocessed_test.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "submissions", "Travelling Salesman_mistral_fewshot.csv")
MODEL_PATH = os.path.join(BASE_DIR, "checkpoints", "mistral_7b_local")

# Strict labels to match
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

def analyze_post(post_text, model, tokenizer):
    system_prompt = f"""You are a highly skilled clinical psychiatrist analyzing social media posts for suicide risk and factors.
    
Task 1: Determine the suicide risk level. Choose EXACTLY ONE from: {RISK_LABELS}
Task 2: If the risk level is NOT Indicator, extract the exact verbatim substring phrase from the post that supports the risk level. Do not extract the whole post. If Indicator, leave empty.
Task 3: Identify any applicable factors from this strict list: {', '.join(FACTOR_LABELS)}

You MUST respond with ONLY a valid JSON object matching this schema, with no markdown formatting or extra text:
{{
    "risk_level": "one of the four labels",
    "evidence": "exact substring from post",
    "factors": ["factor1", "factor2"]
}}

--- Few-Shot Examples ---
Example 1 (Ideation):
Post: "I just want to pass away in my sleep. I do not want to wake up. I want to die peacefully. I wish to die. Otherwise I'll have to kill myself. I hope I die."
Response:
{{
    "risk_level": "Ideation",
    "evidence": "pass away in my sleep; do not want to wake up; want to die peacefully; wish to die; kill myself; hope I die",
    "factors": ["hopelessness"]
}}

Example 2 (Behavior):
Post: "I don't know I've been feeling suicidal since the past 3 days ... I wanna cut my arm too. ... I want to choke myself to death or slit my throat. Hopefully it works today or tomorrow."
Response:
{{
    "risk_level": "Behavior",
    "evidence": "wanna cut my arm; choke myself to death or slit my throat; Hopefully it works today or tomorrow",
    "factors": ["prior self-harm or suicidal thought/attempt", "hopelessness", "physical health/characteristic", "low self-esteem", "interpersonal difficulty", "suicide means (with access)"]
}}

Example 3 (Attempt):
Post: "I have been suffering from depression since I was 12... made an attempt to overcome it... tried to kill myself..."
Response:
{{
    "risk_level": "Attempt",
    "evidence": "made an attempt to overcome it; tried to kill myself",
    "factors": ["mental health issues", "prior self-harm or suicidal thought/attempt"]
}}
"""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f'Post: "{post_text}"'}
    ]
    
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\nPost: \"{post_text}\"<|im_end|>\n<|im_start|>assistant\n"
        
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, 
            max_new_tokens=256, 
            temperature=0.1, 
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
    generated_ids = generated_ids[0][len(inputs.input_ids[0]):]
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    # Robust Parsing
    risk = "Indicator"
    evidence = ""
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
                    
    except Exception as e:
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
    print(f"Loading preprocessed dataset {TEST_FILE}...")
    df = pd.read_csv(TEST_FILE)
    
    print("Initializing Mistral-7B-Instruct-v0.3 in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    if not hasattr(torch, "float8_e8m0fnu"):
        torch.float8_e8m0fnu = None
        
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        max_memory={0: "7GB", "cpu": "12GB"}
    )
    model.eval()
    
    # Process rows
    predictions = []
    print(f"Running Mistral Few-Shot inference on {len(df)} samples...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        post_text = str(row.get('post', ''))
        
        if len(post_text) > 8000:
            post_text = post_text[:8000]
            
        risk, evidence, factors = analyze_post(post_text, model, tokenizer)
        
        predictions.append({
            "row_id": row.get('row_id', f"P{idx:05d}"),
            "risk_level": risk,
            "evidence": evidence,
            "factors": factors
        })
        
    # Save Output
    out_df = pd.DataFrame(predictions)
    out_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved Mistral Few-Shot predictions to {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
