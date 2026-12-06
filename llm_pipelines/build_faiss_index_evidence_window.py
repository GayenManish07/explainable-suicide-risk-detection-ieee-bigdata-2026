import pandas as pd
import json
import faiss
import numpy as np
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = None
from sentence_transformers import SentenceTransformer
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_FILE = os.path.join(BASE_DIR, "data", "preprocessed_train.csv")
INDEX_FILE = os.path.join(BASE_DIR, "data", "train_vectors_v2.index")
METADATA_FILE = os.path.join(BASE_DIR, "data", "train_metadata_v2.json")
WINDOW_SIZE = 150 # characters before and after the evidence

def truncate_post(post, evidence):
    post = str(post)
    evidence = str(evidence)
    
    # If no evidence or evidence not in post, just take the first chunks
    if not evidence or evidence == "nan" or evidence not in post:
        return post[:WINDOW_SIZE*2]
    
    start_idx = post.find(evidence)
    end_idx = start_idx + len(evidence)
    
    window_start = max(0, start_idx - WINDOW_SIZE)
    window_end = min(len(post), end_idx + WINDOW_SIZE)
    
    truncated = post[window_start:window_end]
    if window_start > 0:
        truncated = "..." + truncated
    if window_end < len(post):
        truncated = truncated + "..."
        
    return truncated

def build_vector_db():
    print(f"Loading {TRAIN_FILE}...")
    df = pd.read_csv(TRAIN_FILE)
    
    print("Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    posts_to_embed = []
    metadata = []
    
    for idx, row in df.iterrows():
        post = row.get('post', '')
        risk = row.get('suicide risk', 'Indicator')
        evidence = row.get('evidence for suicide risk level', '')
        
        factors = row.get('factors', '[]')
        if isinstance(factors, str):
            try:
                import ast
                factors = ast.literal_eval(factors)
            except:
                factors = []
                
        truncated = truncate_post(post, evidence if risk != "Indicator" else "")
        posts_to_embed.append(truncated)
        
        metadata.append({
            "id": idx,
            "post_truncated": truncated,
            "risk_level": risk,
            "evidence": evidence,
            "factors": factors
        })
    
    print(f"Encoding {len(posts_to_embed)} truncated posts into embeddings...")
    embeddings = model.encode(posts_to_embed, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')
    
    print("Building FAISS Index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    print(f"Saving FAISS index to {INDEX_FILE}...")
    faiss.write_index(index, INDEX_FILE)
    
    print(f"Saving metadata to {METADATA_FILE}...")
    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print("Done! Vector DB v2 successfully created.")

if __name__ == '__main__':
    build_vector_db()
