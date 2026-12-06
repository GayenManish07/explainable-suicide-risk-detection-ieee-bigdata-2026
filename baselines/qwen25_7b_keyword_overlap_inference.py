import os
import pandas as pd
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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

def get_overlap_score(extracted_keywords, class_keywords_list):
    """
    Calculates a raw overlap score by checking if any extracted keyword
    is a substring of a dictionary keyword, or vice versa.
    """
    score = 0
    extracted_lower = [str(k).lower() for k in extracted_keywords]
    for ex in extracted_lower:
        for ck in class_keywords_list:
            if ex in ck or ck in ex:
                score += 1
    return score

def main():
    keywords_path = os.path.join(BASE_DIR, "artifacts", "class_keywords.json")
    try:
        with open(keywords_path, "r", encoding="utf-8") as f:
            keyword_dict = json.load(f)
    except FileNotFoundError:
        print(f"Error: {keywords_path} not found! You MUST run qwen25_7b_extract_class_keywords.py first.")
        return
        
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "preprocessed_test.csv"))
    
    print("Loading Model in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    if not hasattr(torch, "float8_e8m0fnu"):
        torch.float8_e8m0fnu = None
        
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        quantization_config=bnb_config,
        device_map="auto"
    )
    model.eval()

    system_prompt = """You are a clinical psychiatrist. Analyze this social media post.
Extract the core keywords or short phrases indicating any psychological state, distress, or suicide risk.
Also extract a single verbatim sentence from the post that acts as the strongest evidence of risk.
Output strict JSON:
{
    "keywords": ["word1", "phrase 2"],
    "evidence_sentence": "exact substring from post"
}"""

    predictions = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Reasoning Inference"):
        post = str(row.get('post', ''))
        if len(post) > 8000: post = post[:8000]
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Post: {post}"}
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=200, temperature=0.1, 
                do_sample=True, pad_token_id=tokenizer.eos_token_id
            )
            
        gen_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
        
        extracted_kws = []
        evidence = ""
        try:
            json_match = re.search(r'\{.*\}', gen_text.strip(), re.DOTALL)
            parsed = json.loads(json_match.group(0) if json_match else gen_text)
            extracted_kws = parsed.get("keywords", [])
            evidence = parsed.get("evidence_sentence", "")
        except:
            extracted_kws = []
            
        # Classify Risk Level via Overlap matching
        best_risk = "Indicator"
        best_risk_score = 0
        
        for r_class, r_kws in keyword_dict["risk"].items():
            score = get_overlap_score(extracted_kws, r_kws)
            # Favor Attempt > Behavior > Ideation in case of ties
            if score > best_risk_score:
                best_risk_score = score
                best_risk = r_class
            elif score == best_risk_score and score > 0:
                hierarchy = {"Attempt": 4, "Behavior": 3, "Ideation": 2, "Indicator": 1}
                if hierarchy[r_class] > hierarchy[best_risk]:
                    best_risk = r_class
                
        # Classify Factors via Overlap matching (threshold = 1)
        predicted_factors = []
        for f_class, f_kws in keyword_dict["factors"].items():
            if get_overlap_score(extracted_kws, f_kws) > 0:
                if f_class in FACTOR_LABELS:
                    predicted_factors.append(f_class)
                    
        if best_risk == "Indicator":
            evidence = ""
            
        predictions.append({
            "row_id": row.get('row_id', f"P{idx:05d}"),
            "risk_level": best_risk,
            "evidence": evidence,
            "factors": list(set(predicted_factors))
        })
        
    out_df = pd.DataFrame(predictions)
    out_path = os.path.join(BASE_DIR, "submissions", "reasoning_predictions.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved zero-shot reasoning predictions to {out_path}!")

if __name__ == '__main__':
    main()
