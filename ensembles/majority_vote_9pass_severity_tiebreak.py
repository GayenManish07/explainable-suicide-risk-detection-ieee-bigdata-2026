import os
import pandas as pd
import glob

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")

def main():
    print("Loading all prediction files...")
    csv_files = glob.glob(os.path.join(SUBMISSIONS_DIR, "predictions_*_on_*.csv"))
    
    if len(csv_files) != 9:
        print(f"Warning: Expected 9 prediction files, but found {len(csv_files)}!")
        
    dfs = [pd.read_csv(f) for f in csv_files]
    
    # Merge all DataFrames on row_id
    # We will gather all risk levels and factors per row_id
    
    predictions_map = {}
    
    for df in dfs:
        for _, row in df.iterrows():
            row_id = row['row_id']
            if row_id not in predictions_map:
                predictions_map[row_id] = {
                    "risks": [],
                    "evidence": set(),
                    "factors": set()
                }
            
            predictions_map[row_id]["risks"].append(row['risk_level'])
            
            if pd.notna(row['evidence']) and str(row['evidence']).strip() != "":
                predictions_map[row_id]["evidence"].add(str(row['evidence']).strip())
                
            # factors is a string representation of a list like "['factor1', 'factor2']"
            # need to parse it safely
            factors_str = str(row['factors'])
            if factors_str != "nan" and factors_str.strip() != "[]":
                # Super simple parsing: just strip brackets and quotes, split by comma
                cleaned = factors_str.replace("[", "").replace("]", "").replace("'", "")
                factors_list = [f.strip() for f in cleaned.split(",") if f.strip()]
                predictions_map[row_id]["factors"].update(factors_list)
                
    # Tie-breaking logic
    RISK_WEIGHTS = {"Indicator": 0, "Ideation": 1, "Behavior": 2, "Attempt": 3}
    REVERSE_WEIGHTS = {0: "Indicator", 1: "Ideation", 2: "Behavior", 3: "Attempt"}
    
    final_predictions = []
    
    for row_id, data in predictions_map.items():
        risks = data['risks']
        
        # 1. Majority Voting
        risk_counts = pd.Series(risks).value_counts()
        top_vote_count = risk_counts.iloc[0]
        
        # Check for ties
        tied_risks = risk_counts[risk_counts == top_vote_count].index.tolist()
        
        if len(tied_risks) == 1:
            final_risk = tied_risks[0]
        else:
            # Tie breaker: choose the most severe risk among the tied options
            max_weight = max([RISK_WEIGHTS[r] for r in tied_risks])
            final_risk = REVERSE_WEIGHTS[max_weight]
            
        final_evidence = " | ".join(list(data['evidence']))
        final_factors = list(data['factors'])
        
        # Kaggle requires evidence empty if Indicator
        if final_risk == "Indicator":
            final_evidence = ""
            
        final_predictions.append({
            "row_id": row_id,
            "risk_level": final_risk,
            "evidence": final_evidence,
            "factors": str(final_factors)
        })
        
    final_df = pd.DataFrame(final_predictions)
    out_path = os.path.join(SUBMISSIONS_DIR, "ensemble_final_submission.csv")
    final_df.to_csv(out_path, index=False)
    print(f"Successfully generated {out_path} using 9-way majority voting!")

if __name__ == "__main__":
    main()
