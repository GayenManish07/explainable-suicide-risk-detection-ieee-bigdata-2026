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
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re
import gc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------- CONFIGURATION -----------------
TEST_FILE = os.path.join(BASE_DIR, "data", "preprocessed_test.csv")
TV_INDEX_FILE = os.path.join(BASE_DIR, "data", "train_vectors_tv.tv")
METADATA_FILE = os.path.join(BASE_DIR, "data", "train_metadata_tv.json")
PROFILES_DIR = os.path.join(BASE_DIR, "artifacts", "agentic_profiles")

MODELS = {
    "Lead": "Qwen/Qwen2.5-7B-Instruct",
    "Skeptic": os.path.join(BASE_DIR, "checkpoints", "llama_3_1_8b_local"),
    "Attending": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
}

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
    
    examples_str = ""
    for i in range(top_k):
        idx = int(indices[0][i])
        meta = metadata[idx]
        examples_str += f"Reference Case {i+1}:\n"
        examples_str += f"Post: \"{meta['post_truncated']}\"\n"
        examples_str += f"Expert Diagnosis: Risk: {meta['risk_level']} | Factors: {meta['factors']}\n\n"
    return examples_str.strip()

def parse_llm_json(response_text, requires_profile=False):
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
        
        if requires_profile:
            profile_match = re.search(r'(?i)"updated_profile"\s*:\s*"([^"]+)"', response_text)
            if profile_match:
                updated_profile = profile_match.group(1)

    valid_factors = list(set(valid_factors))
    if risk == "Indicator":
        evidence = ""
        
    if requires_profile:
        return risk, evidence, valid_factors, reasoning, updated_profile
    else:
        return risk, evidence, valid_factors, reasoning

def get_model(role):
    print(f"\n[+] Loading {role} Agent...")
    model_id = MODELS[role]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        max_memory={0: "7GB", "cpu": "12GB"}
    )
    model.eval()
    return model, tokenizer

def unload_model(model, tokenizer):
    print("\n[-] Unloading model to free VRAM...")
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

def get_latest_profile(profile_file, step_index):
    if step_index == 0 or not os.path.exists(profile_file):
        return "No history available. This is the first post."
    
    with open(profile_file, 'r', encoding='utf-8') as f:
        content = f.read()
        
    profiles = content.split("\n---PROFILE_DELIMITER---\n")
    profiles = [p.strip() for p in profiles if p.strip()]
    
    if len(profiles) > 0 and step_index - 1 < len(profiles):
        return profiles[step_index - 1]
    elif len(profiles) > 0:
        return profiles[-1]
    
    return "No history available."

def run_pass_1_lead(df, index, metadata, retriever_model):
    print(f"\n=== PASS 1: Lead Psychiatrist (Qwen) ===")
    model, tokenizer = get_model("Lead")
    os.makedirs(PROFILES_DIR, exist_ok=True)
    
    users = df.groupby('anon_user_id')
    drafts = {}
    
    for user_id, group in tqdm(users, total=len(users)):
        group = group.sort_values(by='post_id')
        user_posts = group.to_dict('records')
        
        profile_file = f"{PROFILES_DIR}/User_{user_id}.txt"
        with open(profile_file, 'w', encoding='utf-8') as f:
            f.write("")
            
        for step, post_row in enumerate(user_posts):
            current_post = post_row['post']
            current_row_id = post_row['row_id']
            
            rag_examples = get_rag_examples(current_post, index, metadata, retriever_model, top_k=2)
            past_profile = get_latest_profile(profile_file, step)
            
            system_instructions = f'''You are the Lead Clinical Psychiatrist analyzing a patient's posts.
Task 1: Reason about the patient's state in a paragraph of logic, incorporating the new post.
Task 2: Determine the suicide risk level exactly from {RISK_LABELS}.
Task 3: If risk is NOT Indicator, extract the exact verbatim quote from the post as evidence. If Indicator, return "none".
Task 4: Identify applicable factors from this exact list: {', '.join(FACTOR_LABELS)}
Task 5: Write a concise updated Psychological Profile summarizing their entire chronological state including this new post. This will act as the Medical Record.

You MUST strictly output a valid JSON object in exactly this format:
{{
    "reasoning": "your chain of thought reasoning logic",
    "risk_level": "Level",
    "evidence": "exact quote or none",
    "factors": ["factor1"],
    "updated_profile": "a concise 2-sentence summary of their psychological state timeline"
}}'''

            user_prompt = f'''[Expert Calibration Cases]
{rag_examples}

[Patient's Medical Record (Past)]
{past_profile}

Latest Post to Analyze: "{current_post}"'''

            messages = [
                {"role": "system", "content": system_instructions},
                {"role": "user", "content": user_prompt}
            ]
            
            try:
                final_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                final_prompt = f"<|im_start|>system\n{system_instructions}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            
            inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=1500, temperature=0.1, do_sample=True, pad_token_id=tokenizer.eos_token_id)
            
            output_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
            risk, evidence, factors, reasoning, updated_profile = parse_llm_json(output_text, requires_profile=True)
            
            drafts[current_row_id] = {
                "risk_level": risk,
                "evidence": evidence,
                "factors": factors,
                "reasoning": reasoning
            }
            
            with open(profile_file, 'a', encoding='utf-8') as f:
                f.write(updated_profile + "\n---PROFILE_DELIMITER---\n")
                
    drafts_path = os.path.join(BASE_DIR, "artifacts", "agent_a_drafts.json")
    with open(drafts_path, "w") as f:
        json.dump(drafts, f)
        
    unload_model(model, tokenizer)

def run_pass_2_skeptic(df):
    print(f"\n=== PASS 2: The Skeptic Reviewer (Llama 3) ===")
    model, tokenizer = get_model("Skeptic")
    
    with open(os.path.join(BASE_DIR, "artifacts", "agent_a_drafts.json"), "r") as f:
        drafts = json.load(f)
        
    users = df.groupby('anon_user_id')
    critiques = {}
    
    for user_id, group in tqdm(users, total=len(users)):
        group = group.sort_values(by='post_id')
        user_posts = group.to_dict('records')
        profile_file = f"{PROFILES_DIR}/User_{user_id}.txt"
        
        for step, post_row in enumerate(user_posts):
            current_post = post_row['post']
            current_row_id = post_row['row_id']
            past_profile = get_latest_profile(profile_file, step)
            
            draft = drafts[str(current_row_id)]
            
            system_instructions = '''You are the Skeptic / Devil's Advocate Reviewer.
Your job is to read the Lead Psychiatrist's diagnosis and find flaws in their logic.
Are they overreacting? Are they missing subtle indicators of hopelessness or substance use?
Output your critique as a single, blunt paragraph challenging their assumptions. Do NOT output JSON. Just write your critique directly.'''

            user_prompt = f'''[Patient's Medical Record (Past)]
{past_profile}

Latest Post: "{current_post}"

[Lead Psychiatrist's Diagnosis]
Risk Level: {draft['risk_level']}
Factors Identified: {draft['factors']}
Their Reasoning: {draft['reasoning']}

Write your critique:'''

            messages = [
                {"role": "system", "content": system_instructions},
                {"role": "user", "content": user_prompt}
            ]
            
            try:
                final_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                final_prompt = f"<|im_start|>system\n{system_instructions}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            
            inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=400, temperature=0.3, do_sample=True, pad_token_id=tokenizer.eos_token_id)
            
            critique = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()
            critiques[current_row_id] = critique
            
    critiques_path = os.path.join(BASE_DIR, "artifacts", "agent_b_critiques.json")
    with open(critiques_path, "w") as f:
        json.dump(critiques, f)
        
    unload_model(model, tokenizer)

def run_pass_3_attending(df):
    print(f"\n=== PASS 3: Senior Attending (DeepSeek R1) ===")
    model, tokenizer = get_model("Attending")
    
    with open(os.path.join(BASE_DIR, "artifacts", "agent_a_drafts.json"), "r") as f:
        drafts = json.load(f)
    with open(os.path.join(BASE_DIR, "artifacts", "agent_b_critiques.json"), "r") as f:
        critiques = json.load(f)
        
    users = df.groupby('anon_user_id')
    final_predictions = []
    
    for user_id, group in tqdm(users, total=len(users)):
        group = group.sort_values(by='post_id')
        user_posts = group.to_dict('records')
        profile_file = f"{PROFILES_DIR}/User_{user_id}.txt"
        
        for step, post_row in enumerate(user_posts):
            current_post = post_row['post']
            current_row_id = post_row['row_id']
            past_profile = get_latest_profile(profile_file, step)
            
            draft = drafts[str(current_row_id)]
            critique = critiques[str(current_row_id)]
            
            system_instructions = f'''You are the Senior Attending Psychiatrist.
Task 1: Review the patient's medical record and latest post.
Task 2: Review the Lead Psychiatrist's Diagnosis and the Skeptic's Critique.
Task 3: Synthesize this debate. Resolve any conflicts in their logic.
Task 4: Determine the final suicide risk level exactly from {RISK_LABELS}.
Task 5: If risk is NOT Indicator, extract the exact verbatim quote from the post as evidence. If Indicator, return "none".
Task 6: Identify applicable factors from this exact list: {', '.join(FACTOR_LABELS)}

You MUST strictly output a valid JSON object in exactly this format:
{{
    "reasoning": "your chain of thought resolving the debate",
    "risk_level": "Level",
    "evidence": "exact quote or none",
    "factors": ["factor1", "factor2"]
}}'''

            user_prompt = f'''[Patient's Medical Record (Past)]
{past_profile}

Latest Post: "{current_post}"

[Agent A: Lead Psychiatrist's Draft]
Risk Level: {draft['risk_level']}
Factors: {draft['factors']}

[Agent B: Skeptic's Critique]
{critique}

Provide your final synthesis and JSON diagnosis.'''

            messages = [
                {"role": "system", "content": system_instructions},
                {"role": "user", "content": user_prompt}
            ]
            
            try:
                final_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                final_prompt = f"<|im_start|>system\n{system_instructions}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            
            inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=1500, temperature=0.1, do_sample=True, pad_token_id=tokenizer.eos_token_id)
            
            output_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
            risk, evidence, factors, reasoning = parse_llm_json(output_text, requires_profile=False)
            
            final_predictions.append({
                "row_id": current_row_id,
                "risk_level": risk,
                "evidence": evidence,
                "factors": str(factors)
            })
            
    out_df = pd.DataFrame(final_predictions)
    out_path = os.path.join(BASE_DIR, "submissions", "agentic_final_submission.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"SUCCESS: {out_path} generated!")
    
    unload_model(model, tokenizer)


def main():
    print(f"Loading test dataset {TEST_FILE}...")
    df = pd.read_csv(TEST_FILE)
    df['post_id'] = pd.to_numeric(df['post_id'], errors='coerce')
    df = df.dropna(subset=['post_id'])
    
    index, metadata, retriever_model = load_rag_db()
    
    run_pass_1_lead(df, index, metadata, retriever_model)
    run_pass_2_skeptic(df)
    run_pass_3_attending(df)
    
    print("True Agentic Workflow Complete!")

if __name__ == "__main__":
    main()
