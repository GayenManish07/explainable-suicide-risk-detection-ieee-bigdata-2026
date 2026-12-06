import pandas as pd
import json
import torch
import os
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==========================================
# QLORA FINE-TUNING CONFIGURATION
# ==========================================
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
TRAIN_FILE = os.path.join(BASE_DIR, "data", "train.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "checkpoints", "qwen_qlora_output")

# Set to True for a quick 100-step dry run to verify VRAM usage.
# Set to False to train on the entire dataset.
TEST_MODE = True 

def load_best_prompt():
    try:
        with open(os.path.join(BASE_DIR, "artifacts", "rlhf_optimized_prompts.json"), "r") as f:
            prompts = json.load(f)
        # Sort by accuracy descending and pick the top one
        best = max(prompts, key=lambda x: x['accuracy'])
        print(f"[+] Loaded RLHF Prompt (Score: {best['accuracy']*100:.2f}%)")
        return best['prompt']
    except Exception as e:
        print("[-] rlhf_optimized_prompts.json not found or invalid. Using fallback prompt.")
        return """You are a highly skilled clinical psychiatrist analyzing social media posts for suicide risk and factors.
Task 1: Determine the suicide risk level. Choose EXACTLY ONE from: ['Indicator', 'Ideation', 'Behavior', 'Attempt']
Task 2: If the risk level is NOT Indicator, extract the exact verbatim substring phrase from the post that supports the risk level. If Indicator, leave empty.
Task 3: Identify any applicable factors.

You MUST respond with ONLY a valid JSON object matching this schema:
{
    "risk_level": "one of the four labels",
    "evidence": "exact substring from post",
    "factors": ["factor1", "factor2"]
}"""

def format_data(df, system_prompt):
    formatted_texts = []
    for _, row in df.iterrows():
        post = str(row.get('post', '')).replace('"', '\\"')
        risk = str(row.get('risk_level', 'Indicator')).strip()
        evidence = str(row.get('evidence', '')).replace('"', '\\"')
        if pd.isna(row.get('evidence')) or evidence.lower() in ['nan', 'none']: 
            evidence = ""
        factors = str(row.get('factors', '[]'))
        if pd.isna(row.get('factors')): 
            factors = "[]"
        
        json_out = f'{{\n    "risk_level": "{risk}",\n    "evidence": "{evidence}",\n    "factors": {factors}\n}}'
        
        # ChatML format natively supported by Qwen
        text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\nPost: \"{post}\"<|im_end|>\n<|im_start|>assistant\n{json_out}<|im_end|>"
        formatted_texts.append(text)
    return formatted_texts

def main():
    print(f"Loading {TRAIN_FILE}...")
    df = pd.read_csv(TRAIN_FILE)
    
    if TEST_MODE:
        print("\n*** TEST MODE ENABLED *** Limiting dataset to 500 rows for dry-run.\n")
        df = df.head(500)
        
    system_prompt = load_best_prompt()
    texts = format_data(df, system_prompt)
    dataset = Dataset.from_dict({"text": texts})
    
    print(f"\n[+] Loading Tokenizer for {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    print(f"[+] Loading Model {MODEL_ID} in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model.config.use_cache = False
    
    print("\n[+] Preparing LoRA Adapters (Targeting all linear layers)...")
    model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(model, peft_config)
    
    # Calculate trainable parameters
    trainable_params, all_param = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable_params:,d} || all params: {all_param:,d} || trainable%: {100 * trainable_params / all_param:.4f}")
    
    print("\n[+] Initializing SFTTrainer...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1, # Very small to prevent OOM
        gradient_accumulation_steps=4, # Simulates batch size of 4
        optim="paged_adamw_8bit",      # Very memory efficient optimizer
        logging_steps=10,
        learning_rate=2e-4,
        fp16=False,
        bf16=True,                     # Qwen loves bfloat16
        max_grad_norm=0.3,
        max_steps=100 if TEST_MODE else -1,
        num_train_epochs=1 if not TEST_MODE else 1,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none"               # Disable wandb to prevent login hang
    )
    
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=1500,
        packing=False
    )
    
    print("\n=======================================================")
    print("STARTING QLORA FINE-TUNING")
    print("=======================================================\n")
    trainer.train()
    
    print(f"\n[+] Saving Fine-Tuned Model Weights to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("\nSUCCESS: QLoRA Fine-Tuning Complete!")
    print(f"You can now load this adapter on top of the base {MODEL_ID} for inference!")

if __name__ == "__main__":
    main()
