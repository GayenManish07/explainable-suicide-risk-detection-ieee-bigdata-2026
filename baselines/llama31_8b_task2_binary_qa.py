import os
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "checkpoints", "llama_3_1_8b_local")
TEST_FILE = os.path.join(BASE_DIR, "data", "preprocessed_test.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "submissions", "llama_task2_factors.csv")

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

def format_prompt(post, factor):
    system_prompt = "Analyze the text properly and respond with exactly 'Yes' or 'No'."
    user_prompt = f'Read the following text:\n"{post}"\n\nQuestion: Does this post indicate the presence of "{factor}"?'
    
    # LLaMA 3 Instruct format
    prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    return prompt

def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    print("Loading model in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model.eval()
    
    # Identify Yes/No token IDs
    yes_token_id = tokenizer("Yes", add_special_tokens=False).input_ids[0]
    no_token_id = tokenizer("No", add_special_tokens=False).input_ids[0]
    
    df_test = pd.read_csv(TEST_FILE)
    
    predictions = []
    
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc="LLaMA Zero-Shot Inference"):
        post = str(row.get('post', ''))
        row_id = row.get('row_id', f"P{idx:05d}")
        
        predicted_factors = []
        
        # Iterate sequentially to prevent VRAM OOM
        for factor in FACTOR_LABELS:
            prompt = format_prompt(post, factor)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                outputs = model(**inputs)
                
            # Get the logits of the last token
            next_token_logits = outputs.logits[0, -1, :]
            
            yes_logit = next_token_logits[yes_token_id].item()
            no_logit = next_token_logits[no_token_id].item()
            
            if yes_logit > no_logit:
                predicted_factors.append(factor)
                
        predictions.append({
            "row_id": row_id,
            "factors": str(predicted_factors)
        })
        
        # Free memory aggressively after each post just in case
        del inputs, outputs, next_token_logits
        torch.cuda.empty_cache()
        
    out_df = pd.DataFrame(predictions)
    out_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Successfully generated LLaMA Binary QA predictions: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
