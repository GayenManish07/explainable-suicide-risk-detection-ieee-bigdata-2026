import os
import pandas as pd
import glob
import ast
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")

def clean_evidence(ev):
    if pd.isna(ev):
        return ""
    ev_str = str(ev).strip()
    if ev_str.lower() in ["none", "null", "nan", ""]:
        return ""
    return ev_str

def get_combined_evidence(evidences, post_text):
    valid_evs = [clean_evidence(e) for e in evidences if clean_evidence(e)]
    if not valid_evs:
        return ""
        
    post_lower = str(post_text).lower()
    
    start_indices = []
    end_indices = []
    
    for ev in valid_evs:
        ev_lower = ev.lower()
        # Sometimes LLMs add quotes around the evidence, let's strip them
        ev_lower = ev_lower.strip('"\'')
        
        idx = post_lower.find(ev_lower)
        if idx != -1:
            start_indices.append(idx)
            end_indices.append(idx + len(ev_lower))
        else:
            # Try to find a substantial chunk of it (e.g. first 20 chars) in case of minor hallucinations
            chunk = ev_lower[:20]
            if len(chunk) >= 10:
                idx_chunk = post_lower.find(chunk)
                if idx_chunk != -1:
                    start_indices.append(idx_chunk)
                    end_indices.append(idx_chunk + len(ev_lower))
            
    if start_indices:
        # Bounding box of all found evidence
        min_start = min(start_indices)
        max_end = max(end_indices)
        
        # Guard against index out of bounds
        max_end = min(max_end, len(str(post_text)))
        
        combined_text = str(post_text)[min_start:max_end]
        return combined_text
    else:
        # Fallback: if we simply couldn't match them to the original text,
        # return the longest predicted string among the models.
        return max(valid_evs, key=len)

def main():
    print("Loading preprocessed_test.csv for original post texts...")
    try:
        test_df = pd.read_csv(os.path.join(DATA_DIR, "preprocessed_test.csv"))
        post_map = dict(zip(test_df['row_id'], test_df['post']))
    except Exception as e:
        print(f"Could not load preprocessed_test.csv: {e}")
        post_map = {}

    csv_files = glob.glob(os.path.join(SUBMISSIONS_DIR, "Travelling Salesman_*.csv"))
    print(f"\nFound {len(csv_files)} CSVs for ensembling:")
    for f in csv_files:
        print(f" - {f}")
        
    if not csv_files:
        print("No CSV files found!")
        return

    dfs = [pd.read_csv(f) for f in csv_files]
    base_df = dfs[0][['row_id']].copy()
    
    final_rows = []
    
    print("\nRunning ensemble voting...")
    for i in range(len(base_df)):
        row_id = base_df.iloc[i]['row_id']
        
        risk_levels = []
        all_factors = []
        evidences = []
        
        for df in dfs:
            if i < len(df) and df.iloc[i]['row_id'] == row_id:
                r = df.iloc[i]
                
                if 'risk_level' in r and not pd.isna(r['risk_level']):
                    risk_levels.append(str(r['risk_level']).strip())
                    
                if 'factors' in r and not pd.isna(r['factors']):
                    try:
                        facts = ast.literal_eval(str(r['factors']))
                        if isinstance(facts, list):
                            all_factors.extend(facts)
                    except:
                        pass
                        
                if 'evidence' in r and not pd.isna(r['evidence']):
                    evidences.append(str(r['evidence']))
                    
        # 1. Majority vote for Risk Level
        if risk_levels:
            final_risk = max(set(risk_levels), key=risk_levels.count)
        else:
            final_risk = "Indicator"
            
        # 2. Voting for Factors (Keep factors predicted by at least 2 models to reduce noise)
        # If you have many models, 2 is a safe threshold. You can change this to 1 (union) if preferred.
        factor_counts = Counter(all_factors)
        final_factors = [f for f, count in factor_counts.items() if count >= 2]
        
        # 3. Combine Evidence (Bounding box in original text)
        post_text = post_map.get(row_id, "")
        final_evidence = get_combined_evidence(evidences, post_text)
        
        # Kaggle requirement: If Indicator, evidence must be empty
        if final_risk == "Indicator":
            final_evidence = ""
            
        final_rows.append({
            "row_id": row_id,
            "risk_level": final_risk,
            "evidence": final_evidence,
            "factors": str(final_factors)
        })

    out_df = pd.DataFrame(final_rows)
    out_file = os.path.join(SUBMISSIONS_DIR, "Travelling Salesman_ensemble_voted.csv")
    out_df.to_csv(out_file, index=False)
    print(f"\nSUCCESS: Saved ensemble to {out_file}")

if __name__ == "__main__":
    main()
