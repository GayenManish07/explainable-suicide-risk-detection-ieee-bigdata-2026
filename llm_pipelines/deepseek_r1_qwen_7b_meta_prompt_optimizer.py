import os
import sys

# MUST be at the very top before any transformers/torch imports
sys.modules['torchvision'] = None
sys.modules['torchaudio'] = None

import pandas as pd
import json
import numpy as np
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re
import gc
import random

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------- CONFIGURATION -----------------
TRAIN_FILE = os.path.join(BASE_DIR, "data", "train.csv")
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

NUM_USERS_TO_SAMPLE = 5
NUM_OPTIMIZATION_STEPS = 3

BASE_PROMPT = f'''You are a clinical psychiatrist tracking a specific patient's social media posts over time.
Task 1: Read the patient's existing Psychological Profile (which summarizes their history up to this point).
Task 2: Reason about the patient's state in a paragraph of logic, incorporating the new post.
Task 3: Determine the suicide risk level exactly from {RISK_LABELS}.
Task 4: If risk is NOT Indicator, extract the exact verbatim quote from the post as evidence. If Indicator, return "none".
Task 5: Identify applicable factors from this exact list: {', '.join(FACTOR_LABELS)}
Task 6: Write a concise updated Psychological Profile summarizing their entire chronological state including this new post.

You MUST strictly output a valid JSON object in exactly this format:
{{
    "reasoning": "your chain of thought reasoning logic",
    "risk_level": "Level",
    "evidence": "exact quote or none",
    "factors": ["factor1", "factor2"],
    "updated_profile": "a concise 2-sentence summary of the patient's chronological psychological state"
}}'''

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

def evaluate_prompt(current_prompt, df_sample, model, tokenizer):
    users = df_sample.groupby('anon_user_id')
    failures = []
    correct_count = 0
    total_count = 0
    
    for user_id, group in tqdm(users, desc="Evaluating Dataset"):
        group = group.sort_values(by='post_id')
        user_posts = group.to_dict('records')
        
        past_profile = "No history available. This is the first post."
        
        for post_row in user_posts:
            current_post = post_row['post']
            true_risk = str(post_row.get('suicide risk', 'Indicator')).strip().title()
            
            user_prompt = f'''[Patient's Past Psychological Profile]
{past_profile}

Latest Post to Analyze: "{current_post}"'''

            messages = [
                {"role": "system", "content": current_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            try:
                final_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                final_prompt = f"<|im_start|>system\n{current_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            
            inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=1500, temperature=0.1, do_sample=True, pad_token_id=tokenizer.eos_token_id)
            
            output_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
            pred_risk, pred_ev, pred_factors, reasoning, past_profile = parse_llm_json(output_text)
            
            # Simple match evaluation
            total_count += 1
            if pred_risk.lower() == true_risk.lower():
                correct_count += 1
            else:
                failures.append({
                    "post": current_post,
                    "true_risk": true_risk,
                    "predicted_risk": pred_risk,
                    "model_reasoning": reasoning
                })
                
    accuracy = correct_count / total_count if total_count > 0 else 0
    return accuracy, failures

def optimize_prompt(current_prompt, failures, model, tokenizer):
    # Sample a few failures to not blow up context length
    sample_failures = random.sample(failures, min(5, len(failures)))
    
    failure_text = ""
    for idx, f in enumerate(sample_failures):
        failure_text += f"Failure {idx+1}:\n"
        failure_text += f"Post: {f['post']}\n"
        failure_text += f"Model predicted: {f['predicted_risk']}\n"
        failure_text += f"True label was: {f['true_risk']}\n"
        failure_text += f"Model's flawed reasoning: {f['model_reasoning']}\n\n"
        
    meta_prompt = f'''You are an Expert Prompt Engineer and Clinical Evaluator.
The current system prompt for a clinical suicide risk classifier achieved sub-optimal accuracy.
Here is the current prompt:
<CURRENT_PROMPT>
{current_prompt}
</CURRENT_PROMPT>

Here are specific cases where this prompt failed:
{failure_text}

Task: Analyze why the model failed on these cases. Did the instructions confuse it? Did it misinterpret the definitions of Ideation vs Behavior? 
Rewrite the prompt to explicitly prevent these mistakes while maintaining the strict JSON output format required.
Wrap your new prompt inside <PROMPT> and </PROMPT> tags.'''

    messages = [{"role": "user", "content": meta_prompt}]
    try:
        final_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        final_prompt = f"<|im_start|>user\n{meta_prompt}<|im_end|>\n<|im_start|>assistant\n"
        
    inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=2000, temperature=0.7, do_sample=True, pad_token_id=tokenizer.eos_token_id)
    
    output_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
    
    # Extract the new prompt
    new_prompt_match = re.search(r'<PROMPT>(.*?)</PROMPT>', output_text, re.DOTALL)
    if new_prompt_match:
        return new_prompt_match.group(1).strip()
    return current_prompt

def main():
    print(f"Loading {TRAIN_FILE}...")
    df = pd.read_csv(TRAIN_FILE)
    
    # Clean up df
    df['post_id'] = pd.to_numeric(df['post_id'], errors='coerce')
    df = df.dropna(subset=['post_id'])
    
    # Sample K users randomly for validation
    unique_users = df['anon_user_id'].unique()
    sampled_users = random.sample(list(unique_users), NUM_USERS_TO_SAMPLE)
    df_sample = df[df['anon_user_id'].isin(sampled_users)]
    
    print(f"Sampled {len(sampled_users)} users ({len(df_sample)} posts) for RLHF Optimization.")
    
    print(f"\n[+] Loading Meta-Optimizer Model {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map="auto", max_memory={0: "7GB", "cpu": "12GB"}
    )
    model.eval()
    
    current_prompt = BASE_PROMPT
    prompt_history = []
    
    for step in range(NUM_OPTIMIZATION_STEPS):
        print(f"\n--- OPTIMIZATION STEP {step+1}/{NUM_OPTIMIZATION_STEPS} ---")
        accuracy, failures = evaluate_prompt(current_prompt, df_sample, model, tokenizer)
        
        print(f"Accuracy: {accuracy*100:.2f}% | Failures: {len(failures)}")
        
        prompt_history.append({
            "step": step,
            "accuracy": accuracy,
            "prompt": current_prompt
        })
        
        if accuracy == 1.0 or len(failures) == 0:
            print("Maximum accuracy achieved! Stopping optimization.")
            break
            
        print("Optimizing Prompt via RLHF Meta-Prompting...")
        current_prompt = optimize_prompt(current_prompt, failures, model, tokenizer)
        
    print("\n=== OPTIMIZATION COMPLETE ===")
    best_prompt_obj = max(prompt_history, key=lambda x: x['accuracy'])
    print(f"Best Accuracy: {best_prompt_obj['accuracy']*100:.2f}% at Step {best_prompt_obj['step']}")
    
    out_path = os.path.join(BASE_DIR, "artifacts", "rlhf_optimized_prompts.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(prompt_history, f, indent=4)
        
    print(f"\nSaved all prompt generations to {out_path}!")

if __name__ == "__main__":
    main()
