import os
import pandas as pd
import ast

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def analyze_chronology(csv_file):
    print(f"Analyzing Chronology of Suicide Risk Stages in {csv_file}")
    print("-" * 50)
    
    # Read the data
    df = pd.read_csv(csv_file)
    
    # Ensure column names are standard (handle capitalization and whitespace issues)
    df.rename(columns=lambda x: x.strip().lower(), inplace=True)
    
    if 'anon_user_id' not in df.columns or 'post_id' not in df.columns or 'suicide risk' not in df.columns:
        print("Error: Required columns ('anon_user_id', 'post_id', 'suicide risk') not found.")
        print(f"Found columns: {df.columns.tolist()}")
        return

    # Sort data by user, then by post order
    # Assuming post_id is numerical and represents the order
    df['post_id'] = pd.to_numeric(df['post_id'], errors='coerce')
    df = df.dropna(subset=['post_id'])
    df = df.sort_values(by=['anon_user_id', 'post_id'])

    # Standardize risk levels for clean output
    risk_mapping = {
        'indicator': 'Indicator',
        'ideation': 'Ideation',
        'behavior': 'Behavior',
        'attempt': 'Attempt'
    }
    
    df['suicide risk'] = df['suicide risk'].astype(str).str.strip().str.lower()
    df['suicide risk'] = df['suicide risk'].map(risk_mapping).fillna('Unknown')
    
    # Group by user and collect their chronological sequence of risk levels
    user_sequences = df.groupby('anon_user_id')['suicide risk'].apply(list).to_dict()
    
    # Let's count the frequency of different progression paths
    path_counts = {}
    
    print("\nSample of Individual User Chronologies:")
    count = 0
    for user_id, sequence in user_sequences.items():
        if count < 10 and len(sequence) > 1: # Print a few examples of users with >1 post
            print(f"User {user_id}: {' -> '.join(sequence)}")
            count += 1
            
        # Create a compressed path (e.g., Ideation -> Ideation -> Behavior becomes Ideation -> Behavior)
        compressed_path = []
        for stage in sequence:
            if not compressed_path or stage != compressed_path[-1]:
                compressed_path.append(stage)
                
        path_str = ' -> '.join(compressed_path)
        path_counts[path_str] = path_counts.get(path_str, 0) + 1

    print("\n" + "="*50)
    print("Most Common Chronological Progression Paths (Compressed):")
    print("="*50)
    
    # Sort paths by frequency
    sorted_paths = sorted(path_counts.items(), key=lambda x: x[1], reverse=True)
    
    for path, freq in sorted_paths[:15]: # Show top 15
        print(f"Path: {path:<50} | Users: {freq}")

if __name__ == "__main__":
    analyze_chronology(os.path.join(BASE_DIR, "data", "preprocessed_train.csv"))
