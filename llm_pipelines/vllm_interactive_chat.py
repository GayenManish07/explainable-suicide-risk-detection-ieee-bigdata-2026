import os
import sys

# ── Environment configuration (MUST be before vLLM imports) ────────────────────
os.environ["PYTORCH_CUDA_ALLOC_CONF"]        = "expandable_segments:True"
os.environ["VLLM_WSL2_ENABLE_PIN_MEMORY"]    = "1"  
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  

import importlib.util
spec = importlib.util.find_spec("nvidia")
if spec and spec.submodule_search_locations:
    nvidia_dir = spec.submodule_search_locations[0]
    nvjitlink_path = os.path.join(nvidia_dir, "nvjitlink", "lib", "libnvJitLink.so.13")
    if os.path.exists(nvjitlink_path):
        import ctypes
        ctypes.CDLL(nvjitlink_path, mode=ctypes.RTLD_GLOBAL)
    else:
        print(f"WARNING: libnvJitLink.so.13 not found at {nvjitlink_path}")

from vllm import LLM, SamplingParams

# ── Select a model by uncommenting ONE of the following blocks ─────────────

# --- Qwen 2.5 (7B Instruct)
# MODEL_ID     = "Qwen/Qwen2.5-7B-Instruct"
# QUANTIZATION = "bitsandbytes"
# LOAD_FORMAT  = "bitsandbytes"

# --- DeepSeek R1 (7B Distill)
# MODEL_ID     = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
# QUANTIZATION = "bitsandbytes"
# LOAD_FORMAT  = "bitsandbytes"

# --- Qwen 3 (8B Base) 
MODEL_ID     = "Qwen/Qwen3-8B"
QUANTIZATION = "bitsandbytes"
LOAD_FORMAT  = "bitsandbytes"

def main():
    print(f"Loading {MODEL_ID} in 4-bit...")
    llm = LLM(
        model=MODEL_ID,
        quantization=QUANTIZATION,
        load_format=LOAD_FORMAT,
        trust_remote_code=True,
        gpu_memory_utilization=0.75,
        max_model_len=4096,
        enforce_eager=True,
    )

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=1024,
    )

    conversation_history = [
        {"role": "system", "content": "You are a helpful and intelligent assistant."}
    ]

    print("\n" + "="*50)
    print("Interactive Chat Bot Initialized!")
    print("Type 'quit' or 'exit' to end the session.")
    print("="*50 + "\n")

    while True:
        try:
            user_input = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            break
            
        if user_input.strip().lower() in ['quit', 'exit']:
            break
            
        if not user_input.strip():
            continue

        conversation_history.append({"role": "user", "content": user_input})

        print("Assistant: ", end="", flush=True)
        
        # We use llm.chat to automatically apply the model's chat template
        outputs = llm.chat(
            conversation_history,
            sampling_params=sampling_params,
            use_tqdm=False
        )
        
        response_text = outputs[0].outputs[0].text.strip()
        print(response_text)
        
        conversation_history.append({"role": "assistant", "content": response_text})

if __name__ == "__main__":
    main()
