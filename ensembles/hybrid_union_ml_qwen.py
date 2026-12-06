"""
APPROACH 3: Hybrid Union Ensemble
Combines Local ML structural predictions (high threshold) with Local LLM (Qwen) semantic predictions via a union ensemble to maximize recall.
"""
import os; import pandas as pd; BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SUBMISSIONS_DIR = os.path.join(BASE_DIR, 'submissions')
import ast
import argparse

def parse_factors(factors_str):
    if pd.isna(factors_str) or factors_str == '[]':
        return set()
    try:
        return set(ast.literal_eval(factors_str))
    except:
        return set()

def hybrid_ensemble(base_path, qwen_path, out_path):
    print(f"Loading Base ML Predictions: {base_path}")
    df_base = pd.read_csv(base_path)
    
    print(f"Loading Qwen LLM Predictions: {qwen_path}")
    df_qwen = pd.read_csv(qwen_path)
    
    df_out = df_base.copy()
    
    for idx in range(len(df_out)):
        f_base = parse_factors(df_base.loc[idx, 'factors'])
        f_qwen = parse_factors(df_qwen.loc[idx, 'factors'])
        
        # Take the Mathematical Union of the two sets of factors!
        combined_factors = f_base.union(f_qwen)
        
        # Save it back as a properly formatted string list
        df_out.loc[idx, 'factors'] = str(sorted(list(combined_factors)))
        
    df_out.to_csv(out_path, index=False)
    print(f"Successfully fused both models! Output saved to: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=str, default=os.path.join(SUBMISSIONS_DIR, 'two_model_submission.csv'))
    parser.add_argument('--qwen', type=str, default=os.path.join(SUBMISSIONS_DIR, 'Travelling Salesman_qwen_fewshot.csv'))
    parser.add_argument('--out', type=str, default=os.path.join(SUBMISSIONS_DIR, 'hybrid_submission.csv'))
    args = parser.parse_args()
    
    hybrid_ensemble(args.base, args.qwen, args.out)

