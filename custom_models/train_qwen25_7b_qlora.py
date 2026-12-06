import os
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = None
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    
    # 1. 4-bit Quantization Config (CRITICAL FOR 8GB VRAM)
    # This prevents Out of Memory errors by loading weights in NF4 precision.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 # Speeds up computation on modern GPUs
    )
    
    print("Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Qwen doesn't have an official pad token, so we map it to eos_token for batching
    tokenizer.pad_token = tokenizer.eos_token 
    tokenizer.padding_side = "right"
    
    print("Loading Model in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto" # Let accelerate figure out the optimal GPU placement
    )
    
    # Enable Gradient Checkpointing to save massive amounts of VRAM during backward pass
    # use_reentrant=False is required for memory-efficient checkpointing in modern PyTorch
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    
    # Prepare model for PEFT (freezes base weights, casts layernorms to fp32 for stability)
    model = prepare_model_for_kbit_training(model)
    
    # 3. LoRA Config
    # We target all linear layers to maximize learning capability without exploding parameter count.
    peft_config = LoraConfig(
        r=16, # Rank
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    
    # 4. Load Dataset
    train_jsonl_path = os.path.join(BASE_DIR, "data", "train.jsonl")
    print(f"Loading dataset from {train_jsonl_path}...")
    dataset = load_dataset("json", data_files=train_jsonl_path, split="train")
    
    # Map the ChatML format into a single raw text string for training
    def apply_chat_template(example):
        example["text"] = tokenizer.apply_chat_template(
            example["messages"], 
            tokenize=False, 
            add_generation_prompt=False
        )
        return example
        
    dataset = dataset.map(apply_chat_template, num_proc=4)
    
    # 5. Training Arguments heavily optimized for an 8GB RTX 4070
    #from trl import SFTConfig

    output_dir = os.path.join(BASE_DIR, "checkpoints", "qwen_lora_output")
    os.makedirs(output_dir, exist_ok=True)
    training_args = SFTConfig(
        output_dir=output_dir,
        dataset_text_field="text",
        max_length=512,
        per_device_train_batch_size=1,        
        gradient_accumulation_steps=16,       
        optim="paged_adamw_8bit",             
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        save_strategy="epoch",
        logging_steps=10,
        num_train_epochs=3,                   
        max_steps=-1,
        fp16=False,
        bf16=True,                             
        gradient_checkpointing=True,          
        # Let TRL safely clean up raw strings after tokenization
        remove_unused_columns=True            
    )
    
    # 6. Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_args,
    )
    
    print("Starting QLoRA Fine-tuning...")
    trainer.train()
    
    print("Saving trained adapter...")
    output_model_dir = os.path.join(BASE_DIR, "checkpoints", "qwen_lora_final")
    os.makedirs(output_model_dir, exist_ok=True)
    trainer.model.save_pretrained(output_model_dir)
    tokenizer.save_pretrained(output_model_dir)
    print(f"Training complete! Adapter saved to {output_model_dir}")

if __name__ == "__main__":
    main()
