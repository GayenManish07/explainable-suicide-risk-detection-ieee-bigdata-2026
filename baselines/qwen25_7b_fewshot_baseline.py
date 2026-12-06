import pandas as pd
import os
import sys
import json
import re
from tqdm import tqdm
import warnings

import torch
# Monkey-patch to bypass transformers import bug with older torch versions
if not hasattr(torch, 'float8_e8m0fnu'):
    torch.float8_e8m0fnu = None

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. Setup 4-bit Quantization Config for 8GB VRAM
# This is crucial so the 7B model fits onto your RTX 4070 without crashing.
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

print("Loading Qwen2.5-7B-Instruct LLM in 4-bit mode (This might take a while for the first download)...")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto" # Let accelerate figure out the optimal GPU placement
)

# Define our categories for the prompt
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

def analyze_post(post_text: str) -> dict:
    """
    Analyzes a post and returns the risk level, evidence, and factors using a Generative LLM.
    """
    if not isinstance(post_text, str) or not post_text.strip():
        return {"risk_level": "Indicator", "evidence": "", "factors": []}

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
        {"role": "user", "content": f"Post: \"{post_text}\""}
    ]
    
    # Format the prompt using the model's chat template
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # Generate response
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=256,
            temperature=0.1, # Keep it deterministic for JSON output
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
    # Extract only the newly generated tokens (ignore the prompt tokens)
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # Parse the JSON response
    risk = "Indicator"
    evidence = ""
    valid_factors = []
    
    try:
        # We use a regex search to find the JSON block in case the LLM ignored our "no markdown" rule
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
        
        # Validate factors with case-insensitivity and whitespace stripping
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
        # Fallback: Parse the raw text directly if JSON parsing completely fails
        response_lower = response_text.lower()
        
        # Fallback Risk Parsing
        for label in RISK_LABELS:
            if label.lower() in response_lower:
                risk = label
                
        # Fallback Evidence Parsing
        evidence_match = re.search(r'(?i)"evidence"\s*:\s*"([^"]+)"', response_text)
        if evidence_match:
            evidence = evidence_match.group(1)
            
        # Fallback Factor Parsing (Search for any mentioned factors in the text)
        for label in FACTOR_LABELS:
            if label.lower() in response_lower:
                valid_factors.append(label)

    # Deduplicate valid factors
    valid_factors = list(set(valid_factors))
    
    # Final Validation
    if risk == "Indicator":
        evidence = ""
        
    return {
        "risk_level": risk,
        "evidence": evidence,
        "factors": valid_factors
    }


def process_dataset(input_csv: str, output_csv: str, team_name: str = "Travelling Salesman"):
    print(f"Loading dataset from {input_csv}...")
    try:
        if input_csv.endswith('.xlsx'):
            df = pd.read_excel(input_csv)
        else:
            df = pd.read_csv(input_csv)
    except FileNotFoundError:
        print(f"Error: Could not find {input_csv}.")
        return
    
    text_col = 'text' if 'text' in df.columns else df.columns[1] if len(df.columns) > 1 else None
    id_col = 'row_id' if 'row_id' in df.columns else df.columns[0]
    
    if not text_col:
        print("Could not identify the text column in the dataset.")
        return
        
    results = []
    total_posts = len(df)
    
    print(f"Processing {total_posts} posts using 4-bit Qwen2.5-7B LLM...")
    for index, row in tqdm(df.iterrows(), total=total_posts, desc="Generating"):
        row_id = row[id_col]
        text = str(row[text_col])
        
        prediction = analyze_post(text)
        
        results.append({
            "row_id": row_id,
            "risk_level": prediction["risk_level"],
            "evidence": prediction["evidence"],
            "factors": str(prediction["factors"])
        })
            
    output_df = pd.DataFrame(results)
    
    output_filename = f"{team_name}.csv" if not output_csv else output_csv
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    output_df.to_csv(output_filename, index=False)
    print(f"Saved submission file to {output_filename}")

if __name__ == "__main__":
    INPUT_FILE = os.path.join(BASE_DIR, "data", "leaderboard.xlsx")
    TEAM_NAME = "Travelling Salesman"
    OUTPUT_FILE = os.path.join(BASE_DIR, "submissions", f"{TEAM_NAME}_qwen_baseline.csv")
    
    process_dataset(INPUT_FILE, OUTPUT_FILE, TEAM_NAME)
