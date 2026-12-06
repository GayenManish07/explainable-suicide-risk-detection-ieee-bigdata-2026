import os
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = None
import pandas as pd
import json
import re
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    base_model_id = "Qwen/Qwen2.5-7B-Instruct"
    adapter_path = os.path.join(BASE_DIR, "checkpoints", "qwen_lora_final")
    test_csv = os.path.join(BASE_DIR, "data", "preprocessed_test.csv")
    output_json = os.path.join(BASE_DIR, "submissions", "qwen_lora_predictions.json")
    
    # 1. Load in 4-bit to respect the 8GB VRAM constraint
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    print("Loading Base Model in 4-bit...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    
    print("Fusing LoRA Adapter...")
    # Load the fine-tuned LoRA weights on top of the base model
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    
    print(f"Loading test data from {test_csv}...")
    try:
        df = pd.read_csv(test_csv)
    except FileNotFoundError:
        print(f"Error: Could not find {test_csv}. Please ensure it exists.")
        return
        
    results = []
    
    # The exact same system prompt used in training
    system_prompt = """You are a highly skilled clinical psychiatrist analyzing social media posts for suicide risk and factors.
You must analyze the user's post and output a strict JSON object with EXACTLY these three keys:
1. "subtask_1_risk_level": The risk level (Indicator, Ideation, Behavior, Attempt).
2. "subtask_1_evidence": The exact verbatim substring from the post as evidence. Leave empty if risk is Indicator.
3. "subtask_2_factors": A list of applicable suicide factors from the taxonomy. Leave empty [] if none apply.
Do not output any markdown or conversational text."""

    print("Running Inference...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating Predictions"):
        post_text = str(row.get("post_text", ""))
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Post: \"{post_text}\""}
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        # 2. Deterministic Generation
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.1,    # Low temperature to prevent hallucinating JSON schema
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
            
        # Extract only the newly generated response (exclude the prompt)
        generated_ids = outputs[0][len(inputs.input_ids[0]):]
        response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # 3. Robust JSON Parsing
        risk_level = "Indicator"
        evidence = ""
        factors = []
        
        try:
            # Use regex to find the JSON block in case the model adds extra text
            json_match = re.search(r'\{.*\}', response_text.strip(), re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
            else:
                parsed = json.loads(response_text)
                
            risk_level = parsed.get("subtask_1_risk_level", "Indicator")
            evidence = parsed.get("subtask_1_evidence", "")
            factors = parsed.get("subtask_2_factors", [])
            
            if not isinstance(factors, list):
                factors = []
                
        except Exception as e:
            # Fallback if the JSON is completely malformed
            print(f"Failed to parse JSON for row {idx}. Raw output: {response_text}")
            
        results.append({
            "post_text": post_text,
            "risk_level": risk_level,
            "evidence": evidence,
            "factors": factors,
            "raw_output": response_text
        })
        
    # 4. Save Final Output
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        
    print(f"Done! All predictions saved to {output_json}")

if __name__ == "__main__":
    main()
