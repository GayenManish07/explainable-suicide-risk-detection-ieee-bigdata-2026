import os
import json
import faiss
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_FILE = os.path.join(BASE_DIR, "data", "train_vectors_v2.index")
METADATA_FILE = os.path.join(BASE_DIR, "data", "train_metadata_v2.json")

def main():
    print("Loading FAISS Index and Metadata...")
    index = faiss.read_index(INDEX_FILE)
    
    with open(METADATA_FILE, 'r') as f:
        metadata = json.load(f)
        
    num_vectors = index.ntotal
    print(f"Total vectors in database: {num_vectors}")
    
    # Extract vectors from FAISS index
    vectors = np.array([index.reconstruct(i) for i in range(num_vectors)])
    
    # Extract labels for Task 1 (Risk Level) and Task 2 (Factors)
    risk_labels = []
    factor_labels = []
    
    for meta in metadata:
        risk_labels.append(meta.get('risk_level', 'Indicator'))
        
        # For Task 2 (multi-label), we will simplify the visualization by 
        # assigning the FIRST factor it has, or 'None' if empty.
        factors = meta.get('factors', [])
        if len(factors) > 0:
            factor_labels.append(factors[0])
        else:
            factor_labels.append("No Factors")
            
    print("Running t-SNE dimensionality reduction (this may take a few seconds)...")
    # Reduce the 384 dimensions down to 2 dimensions for visualization
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    vectors_2d = tsne.fit_transform(vectors)
    
    # Create a DataFrame for easy plotting with Seaborn
    df = pd.DataFrame({
        'x': vectors_2d[:, 0],
        'y': vectors_2d[:, 1],
        'Risk Level (Task 1)': risk_labels,
        'Primary Factor (Task 2)': factor_labels
    })
    
    # Set up the matplotlib figure (1 row, 2 columns)
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle("t-SNE Visualization of Vector Embeddings in RAG Database", fontsize=16)
    
    # --- Plot 1: Task 1 (Risk Levels) ---
    sns.scatterplot(
        data=df, 
        x='x', y='y', 
        hue='Risk Level (Task 1)', 
        palette=['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c'], # Custom colors for severity
        hue_order=['Indicator', 'Ideation', 'Behavior', 'Attempt'],
        ax=axes[0],
        alpha=0.7,
        s=40
    )
    axes[0].set_title("Task 1: Suicide Risk Levels")
    axes[0].set_xlabel("t-SNE Dimension 1")
    axes[0].set_ylabel("t-SNE Dimension 2")
    axes[0].legend(title="Risk Level")
    
    # --- Plot 2: Task 2 (Factors) ---
    # Because there are 24 factors, plotting all of them makes it too messy. 
    # Let's group rare factors into "Other" to keep the legend clean.
    top_factors = df['Primary Factor (Task 2)'].value_counts().nlargest(10).index
    df['Display Factor'] = df['Primary Factor (Task 2)'].apply(lambda x: x if x in top_factors else 'Other Factors')
    
    sns.scatterplot(
        data=df, 
        x='x', y='y', 
        hue='Display Factor', 
        palette="tab20",
        ax=axes[1],
        alpha=0.7,
        s=30
    )
    axes[1].set_title("Task 2: Primary Identified Factors (Top 10)")
    axes[1].set_xlabel("t-SNE Dimension 1")
    axes[1].set_ylabel("t-SNE Dimension 2")
    
    # Place legend outside the plot
    axes[1].legend(title="Primary Factor", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    out_img = os.path.join(BASE_DIR, "assets", "vector_embeddings_visualization.png")
    os.makedirs(os.path.dirname(out_img), exist_ok=True)
    plt.savefig(out_img, dpi=300, bbox_inches='tight')
    print(f"Visualization saved successfully to '{out_img}'")
    
    # Display if running interactively
    plt.show()

if __name__ == '__main__':
    main()
