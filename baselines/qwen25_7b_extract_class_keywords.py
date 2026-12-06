import os
import pandas as pd
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import ast
import re
import collections

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def parse_factors(factors_str):
    if pd.isna(factors_str) or factors_str == "":
        return []
    try:
        parsed = ast.literal_eval(factors_str)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed]
    except:
        pass
    return [x.strip() for x in str(factors_str).split(',') if x.strip()]

def main():
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "preprocessed_train.csv"))
    
    # We sample a subset to significantly speed up dictionary creation, 
    # capturing the distribution of keywords without waiting 1 hour.
    print("Sampling 300 posts from train set to build keyword dictionary rapidly...")
    df = df.sample(300, random_state=42) 
    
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

    system_prompt = """You are a clinical psychiatrist. 
Given a social media post and its ground-truth suicide risk level and psychiatric factors, extract a short list of EXACT KEYWORDS or short phrases directly from the post that perfectly justify why it belongs to that risk level and has those factors.
Output your response as strict JSON:
{
    "risk_keywords": ["word1", "phrase 2"],
    "factor_keywords": ["word3", "phrase 4"]
}
Do not include conversational text."""

    class_keywords = {
        "Indicator": [], "Ideation": [], "Behavior": [], "Attempt": []
    }
    factor_keywords = {}

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Keywords"):
        post = str(row.get('post', ''))
        if len(post) > 8000: post = post[:8000]
        
        risk = str(row.get('suicide risk', 'Indicator')).strip()
        factors = parse_factors(row.get('factors', ''))
        
        user_content = f"Post: {post}\nGround Truth Risk: {risk}\nGround Truth Factors: {factors}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=150, temperature=0.1, 
                do_sample=True, pad_token_id=tokenizer.eos_token_id
            )
            
        gen_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
        
        try:
            json_match = re.search(r'\{.*\}', gen_text.strip(), re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
            else:
                parsed = json.loads(gen_text)
                
            r_kws = parsed.get("risk_keywords", [])
            f_kws = parsed.get("factor_keywords", [])
            
            # Map risk keywords
            for label in class_keywords.keys():
                if risk.lower() == label.lower():
                    class_keywords[label].extend([k.lower() for k in r_kws])
                    
            # Map factor keywords
            for fac in factors:
                if fac not in factor_keywords:
                    factor_keywords[fac] = []
                factor_keywords[fac].extend([k.lower() for k in f_kws])
        except Exception:
            pass
            
    # Save the most frequent keywords to a JSON file
    final_dict = {"risk": {}, "factors": {}}
    for k, v in class_keywords.items():
        counts = collections.Counter(v)
        final_dict["risk"][k] = [word for word, count in counts.most_common(50)]
        
    for k, v in factor_keywords.items():
        counts = collections.Counter(v)
        final_dict["factors"][k] = [word for word, count in counts.most_common(50)]
        
    out_path = os.path.join(BASE_DIR, "artifacts", "class_keywords.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_dict, f, indent=4)
    print(f"\nKeyword dictionary successfully saved to {out_path}!")

if __name__ == '__main__':
    main()
