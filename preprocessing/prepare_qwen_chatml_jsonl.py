import os
import pandas as pd
import json
import ast

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def parse_factors(factors_str):
    """
    Safely parse the factors column which might be a string representation 
    of a list, a comma-separated string, or empty.
    """
    if pd.isna(factors_str) or factors_str == "":
        return []
    
    # Handle if it's already a list (unlikely in CSV but safe)
    if isinstance(factors_str, list):
        return factors_str
        
    try:
        # Try evaluating as a literal list string e.g. "['factor1', 'factor2']"
        parsed = ast.literal_eval(factors_str)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed]
        return []
    except (ValueError, SyntaxError):
        # Fallback to comma separated string
        return [x.strip() for x in str(factors_str).split(',') if x.strip()]

def main():
    print("Loading CSV data...")
    # Update filename if your actual file is named differently
    input_csv = os.path.join(BASE_DIR, 'data', 'train.csv') 
    try:
        df = pd.read_csv(input_csv)
    except FileNotFoundError:
        print(f"Error: Could not find {input_csv}. Please ensure the file exists.")
        return
    
    # System prompt strictly instructing the model on the output format
    system_prompt = """You are a highly skilled clinical psychiatrist analyzing social media posts for suicide risk and factors.
You must analyze the user's post and output a strict JSON object with EXACTLY these three keys:
1. "subtask_1_risk_level": The risk level (Indicator, Ideation, Behavior, Attempt).
2. "subtask_1_evidence": The exact verbatim substring from the post as evidence. Leave empty if risk is Indicator.
3. "subtask_2_factors": A list of applicable suicide factors from the taxonomy. Leave empty [] if none apply.
Do not output any markdown or conversational text."""

    output_file = os.path.join(BASE_DIR, 'data', 'train.jsonl')
    print(f"Converting data to {output_file} in Qwen ChatML format...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            # Adjust these keys if your actual CSV headers differ!
            post = str(row.get('post_text', row.get('post', '')))
            risk = str(row.get('risk_level', row.get('suicide risk', 'Indicator'))).strip()
            
            evidence_key = 'evidence' if 'evidence' in row else 'evidence for suicide risk level'
            evidence = str(row.get(evidence_key, '')).strip()
            if pd.isna(row.get(evidence_key)) or risk.lower() == 'indicator':
                evidence = ""
                
            factors_raw = row.get('factors', '')
            factors = parse_factors(factors_raw)
            
            # The target strict JSON response we want the model to learn to generate
            target_json = {
                "subtask_1_risk_level": risk,
                "subtask_1_evidence": evidence,
                "subtask_2_factors": factors
            }
            
            # Construct the ChatML standard format
            chat = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Post: \"{post}\""},
                    {"role": "assistant", "content": json.dumps(target_json, ensure_ascii=False)}
                ]
            }
            
            f.write(json.dumps(chat, ensure_ascii=False) + '\n')
            
    print(f"Success! Processed {len(df)} samples into {output_file}.")

if __name__ == '__main__':
    main()
