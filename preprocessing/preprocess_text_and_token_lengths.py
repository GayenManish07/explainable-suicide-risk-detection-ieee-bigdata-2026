import os
import pandas as pd
import re
from transformers import AutoTokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def clean_text(text):
    if pd.isna(text):
        return ""
    # Replace multiple whitespaces (spaces, tabs, newlines) with a single space
    return re.sub(r'\s+', ' ', str(text)).strip()

def process_file(input_file, output_file, text_column='post'):
    print(f"Processing {input_file}...")
    df = pd.read_csv(input_file)
    
    # If the column is named differently, find it
    if text_column not in df.columns:
        if 'post_text' in df.columns:
            text_column = 'post_text'
        else:
            print(f"Could not find text column in {input_file}")
            return df
            
    df[text_column] = df[text_column].apply(clean_text)
    df.to_csv(output_file, index=False)
    print(f"Saved cleaned data to {output_file}")
    return df

def main():
    # 1. Clean Data
    train_df = process_file(
        os.path.join(BASE_DIR, 'data', 'train.csv'),
        os.path.join(BASE_DIR, 'data', 'preprocessed_train.csv'),
    )
    test_df = process_file(
        os.path.join(BASE_DIR, 'data', 'leaderboard.csv'),
        os.path.join(BASE_DIR, 'data', 'preprocessed_test.csv'),
    )
    
    # 2. Calculate Token Lengths
    print("\nLoading Qwen2.5-7B Tokenizer to calculate max sequence length...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    
    max_train_len = 0
    max_test_len = 0
    
    # Calculate for train
    train_texts = train_df['post'].tolist()
    train_tokens = tokenizer(train_texts, add_special_tokens=False)['input_ids']
    max_train_len = max(len(tokens) for tokens in train_tokens)
    
    # Calculate for test
    test_texts = test_df['post'].tolist()
    test_tokens = tokenizer(test_texts, add_special_tokens=False)['input_ids']
    max_test_len = max(len(tokens) for tokens in test_tokens)
    
    print("\n--- Token Length Statistics ---")
    print(f"Max token length in Train Set: {max_train_len}")
    print(f"Max token length in Test Set:  {max_test_len}")
    print(f"Overall Max Sequence Length:   {max(max_train_len, max_test_len)}")
    print("-------------------------------")
    print("Tip: Set your max_seq_length slightly above this number (e.g., if max is 450, set to 512).")

if __name__ == '__main__':
    main()
