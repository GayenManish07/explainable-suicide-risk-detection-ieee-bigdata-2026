import pandas as pd
import os
import sys
# pyrefly: ignore [missing-import]
import torch
import warnings
from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
from tqdm import tqdm

# Suppress some common HF warnings for cleaner output
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

print("Checking for GPU...")
if not torch.cuda.is_available():
    print("\n" + "="*80)
    print("ERROR: PyTorch cannot detect your GPU!")
    print("Even though you have an RTX 4070, your currently installed version of PyTorch")
    print("only supports the CPU. This is why the previous script took 35+ minutes.")
    print("\nPlease stop this script, activate your 'compete' environment, and run:")
    print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --upgrade")
    print("="*80 + "\n")
    sys.exit(1)

device = torch.device("cuda:0")
print(f"GPU Detected: {torch.cuda.get_device_name(0)}")
print("Loading local models directly onto GPU memory...")

# Enforce GPU for pipeline
zero_shot_classifier = pipeline(
    "zero-shot-classification", 
    model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", 
    device=0
)

# Enforce GPU for QA model
qa_tokenizer = AutoTokenizer.from_pretrained("deepset/deberta-v3-large-squad2")
qa_model = AutoModelForQuestionAnswering.from_pretrained("deepset/deberta-v3-large-squad2").to(device)

RISK_LABELS = ["Indicator", "Ideation", "Behavior", "Attempt"]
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

def analyze_post(post_text: str) -> dict:
    """
    Analyzes a post and returns the risk level, evidence, and factors using local models on GPU.
    """
    if not isinstance(post_text, str) or not post_text.strip():
        return {"risk_level": "Indicator", "evidence": "", "factors": []}

    # 1. Risk Level Prediction
    risk_res = zero_shot_classifier(post_text, candidate_labels=RISK_LABELS, multi_label=False)
    risk_level = risk_res['labels'][0]

    # 2. Evidence Extraction
    evidence = ""
    if risk_level != "Indicator":
        try:
            question = "What phrase shows suicide risk or severe mental health issues?"
            inputs = qa_tokenizer(question, post_text, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()} # Move inputs to GPU
            
            with torch.no_grad():
                outputs = qa_model(**inputs)
            
            answer_start_index = outputs.start_logits.argmax()
            answer_end_index = outputs.end_logits.argmax()
            
            if answer_end_index >= answer_start_index:
                predict_answer_tokens = inputs.input_ids[0, answer_start_index : answer_end_index + 1]
                evidence = qa_tokenizer.decode(predict_answer_tokens, skip_special_tokens=True)
        except Exception:
            pass

    # 3. Factors Identification (Multi-label)
    factor_res = zero_shot_classifier(post_text, candidate_labels=FACTOR_LABELS, multi_label=True)
    
    threshold = 0.5
    factors = [label for label, score in zip(factor_res['labels'], factor_res['scores']) if score > threshold]

    return {
        "risk_level": risk_level,
        "evidence": evidence,
        "factors": factors
    }

def process_dataset(input_csv: str, output_csv: str, team_name: str = "Travelling Salesman"):
    print(f"Loading dataset from {input_csv}...")
    try:
        if input_csv.endswith('.xlsx'):
            df = pd.read_excel(input_csv)
        else:
            df = pd.read_csv(input_csv)
    except FileNotFoundError:
        print(f"Error: Could not find {input_csv}.")
        return
    
    text_col = 'text' if 'text' in df.columns else df.columns[1] if len(df.columns) > 1 else None
    id_col = 'row_id' if 'row_id' in df.columns else df.columns[0]
    
    if not text_col:
        print("Could not identify the text column in the dataset.")
        return
        
    results = []
    total_posts = len(df)
    
    print(f"Processing {total_posts} posts using GPU...")
    # Wrap iteration in tqdm for progress bar
    for index, row in tqdm(df.iterrows(), total=total_posts, desc="Predicting"):
        row_id = row[id_col]
        text = str(row[text_col])
        
        prediction = analyze_post(text)
        
        results.append({
            "row_id": row_id,
            "risk_level": prediction["risk_level"],
            "evidence": prediction["evidence"],
            "factors": str(prediction["factors"])
        })
            
    output_df = pd.DataFrame(results)
    
    output_filename = f"{team_name}.csv" if not output_csv else output_csv
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    output_df.to_csv(output_filename, index=False)
    print(f"Saved submission file to {output_filename}")

if __name__ == "__main__":
    INPUT_FILE = os.path.join(BASE_DIR, "data", "leaderboard.xlsx")
    TEAM_NAME = "Travelling Salesman"
    OUTPUT_FILE = os.path.join(BASE_DIR, "submissions", f"{TEAM_NAME}_deberta_zeroshot_baseline.csv")
    
    process_dataset(INPUT_FILE, OUTPUT_FILE, TEAM_NAME)
