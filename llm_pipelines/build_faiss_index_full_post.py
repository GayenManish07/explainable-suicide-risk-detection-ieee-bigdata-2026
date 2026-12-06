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
INDEX_FILE = os.path.join(BASE_DIR, "data", "train_vectors.index")
METADATA_FILE = os.path.join(BASE_DIR, "data", "train_metadata.json")

def build_vector_db():
    print(f"Loading {TRAIN_FILE}...")
    df = pd.read_csv(TRAIN_FILE)
    
    print("Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # We will embed the 'post' content
    posts = df['post'].astype(str).tolist()
    
    print(f"Encoding {len(posts)} posts into embeddings... This may take a moment.")
    embeddings = model.encode(posts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')
    
    print("Building FAISS Index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension) # L2 distance for similarity
    index.add(embeddings)
    
    print(f"Saving FAISS index to {INDEX_FILE}...")
    faiss.write_index(index, INDEX_FILE)
    
    # Save the metadata (the actual row data so we can retrieve it)
    print(f"Saving metadata to {METADATA_FILE}...")
    metadata = []
    for idx, row in df.iterrows():
        # Clean factors to ensure it's a list (it might be a string representation of a list)
        factors = row.get('factors', '[]')
        if isinstance(factors, str):
            try:
                import ast
                factors = ast.literal_eval(factors)
            except:
                factors = []
                
        metadata.append({
            "id": idx,
            "post": row['post'],
            "risk_level": row.get('suicide risk', 'Indicator'),
            "evidence": row.get('evidence for suicide risk level', ''),
            "factors": factors
        })
        
    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print("Done! Vector DB successfully created.")

if __name__ == '__main__':
    build_vector_db()
