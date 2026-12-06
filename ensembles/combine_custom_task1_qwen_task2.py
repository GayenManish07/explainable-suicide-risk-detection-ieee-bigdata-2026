import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")

def main():
    # Using the best unweighted model for Task 1
    custom_path = os.path.join(SUBMISSIONS_DIR, 'custom_best_unweighted_th025.csv')
    qwen_path = os.path.join(SUBMISSIONS_DIR, 'Travelling Salesman_qwen_fewshot.csv')
    output_path = os.path.join(SUBMISSIONS_DIR, 'Travelling Salesman_Ultimate_Best.csv')
    
    print(f"Loading Task 1 predictions (Risk Level + Evidence) from: {custom_path}")
    df_custom = pd.read_csv(custom_path).sort_values('row_id').reset_index(drop=True)
    
    print(f"Loading Task 2 predictions (Factors) from: {qwen_path}")
    df_qwen = pd.read_csv(qwen_path).sort_values('row_id').reset_index(drop=True)
    
    # Verify row_ids match
    assert (df_custom['row_id'] == df_qwen['row_id']).all(), "Row IDs do not match!"
    
    # Create the bootstrapped ensemble
    df_ensemble = df_custom.copy()
    df_ensemble['factors'] = df_qwen['factors']
    
    df_ensemble.to_csv(output_path, index=False)
    print(f"Saved bootstrapped ensemble to: {output_path}")

if __name__ == "__main__":
    main()
