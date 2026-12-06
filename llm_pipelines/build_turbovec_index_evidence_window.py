"""
build_vector_db_turbovec.py
────────────────────────────
Drop-in replacement for build_vector_db_v2.py using turbovec (TurboQuant) instead of FAISS.

Key differences from the FAISS version:
  • No training step required — turbovec indexes online (just .add()).
  • 8-bit quantised index — near-lossless at 2,400 vectors.
  • Saves to .tv format (TurboQuantIndex native) instead of .index.
  • Also saves a companion embeddings_raw.npy of full float32 vectors for
    the visualisation script (turbovec does not expose stored vectors).

Outputs
-------
  train_vectors_tv.tv        — turbovec index (for retrieval in inference scripts)
  train_metadata_tv.json     — same structure as train_metadata_v2.json (FAISS version)
  train_embeddings_raw.npy   — raw float32 embeddings (used by visualise_embeddings_tv.py)
  train_labels.json          — parallel label arrays for visualisation
"""

import ast
import json
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from turbovec import TurboQuantIndex

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# ── File paths ──────────────────────────────────────────────────────────────
TRAIN_FILE      = os.path.join(DATA_DIR, "preprocessed_train.csv")
TV_INDEX_FILE   = os.path.join(DATA_DIR, "train_vectors_tv.tv")
METADATA_FILE   = os.path.join(DATA_DIR, "train_metadata_tv.json")
EMBEDDINGS_FILE = os.path.join(DATA_DIR, "train_embeddings_raw.npy")   # for visualisation
LABELS_FILE     = os.path.join(DATA_DIR, "train_labels.json")           # for visualisation

WINDOW_SIZE = 150   # characters around evidence quote

# Canonical label sets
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
    "sense of responsibility", "meaning in life",
]

# ── Helpers ──────────────────────────────────────────────────────────────────
def normalise_risk(raw: str) -> str:
    """Normalise mixed-case risk labels (e.g. 'indicator' -> 'Indicator')."""
    mapping = {r.lower(): r for r in RISK_LABELS}
    return mapping.get(str(raw).strip().lower(), "Indicator")


def truncate_post(post: str, evidence: str) -> str:
    post     = str(post)
    evidence = str(evidence)
    if not evidence or evidence == "nan" or evidence not in post:
        return post[:WINDOW_SIZE * 2]
    start = post.find(evidence)
    end   = start + len(evidence)
    ws    = max(0, start - WINDOW_SIZE)
    we    = min(len(post), end + WINDOW_SIZE)
    out   = post[ws:we]
    if ws > 0:
        out = "..." + out
    if we < len(post):
        out = out + "..."
    return out


def parse_factors(raw) -> list:
    if isinstance(raw, list):
        return raw
    try:
        parsed = ast.literal_eval(str(raw))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def canonical_factors(raw_factors: list) -> list:
    """Keep only factors that appear in the official FACTOR_LABELS list."""
    valid = {f.lower(): f for f in FACTOR_LABELS}
    seen  = set()
    out   = []
    for f in raw_factors:
        key = str(f).strip().lower()
        if key in valid and valid[key] not in seen:
            out.append(valid[key])
            seen.add(valid[key])
    return out


# ── Main ─────────────────────────────────────────────────────────────────────
def build_vector_db():
    print(f"Loading {TRAIN_FILE} ...")
    df = pd.read_csv(TRAIN_FILE)

    print("Loading SentenceTransformer (all-MiniLM-L6-v2) ...")
    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    posts_to_embed  = []
    metadata        = []
    risk_labels_list = []   # for visualisation (Task 1)
    factor_lists     = []   # for visualisation (Task 2)

    for idx, row in df.iterrows():
        post     = str(row.get("post", ""))
        risk_raw = row.get("suicide risk", "Indicator")
        evidence = row.get("evidence for suicide risk level", "")
        factors  = canonical_factors(parse_factors(row.get("factors", "[]")))
        risk     = normalise_risk(risk_raw)

        truncated = truncate_post(post, evidence if risk != "Indicator" else "")
        posts_to_embed.append(truncated)

        metadata.append({
            "id":             idx,
            "post_truncated": truncated,
            "risk_level":     risk,
            "evidence":       str(evidence),
            "factors":        factors,
        })
        risk_labels_list.append(risk)
        factor_lists.append(factors)

    print(f"Encoding {len(posts_to_embed)} posts ...")
    embeddings = encoder.encode(
        posts_to_embed, show_progress_bar=True, convert_to_numpy=True
    ).astype("float32")

    # ── Build turbovec index ─────────────────────────────────────────────────
    dim = embeddings.shape[1]   # 384 for all-MiniLM-L6-v2
    print(f"Building TurboQuantIndex (dim={dim}, bit_width=4) ...")
    # turbovec supports bit_width in {2, 3, 4}. 4-bit gives the best recall
    # at our small corpus size (1,635 vectors) while still cutting memory 8x
    # vs float32 FAISS (4-bit = 0.5 bytes/dim vs 4 bytes/dim).
    index = TurboQuantIndex(dim=dim, bit_width=4)
    index.add(embeddings)

    print(f"Saving turbovec index  -> {TV_INDEX_FILE}")
    index.write(TV_INDEX_FILE)

    print(f"Saving metadata        -> {METADATA_FILE}")
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    # Save raw float32 embeddings + labels for visualise_embeddings_tv.py
    print(f"Saving raw embeddings  -> {EMBEDDINGS_FILE}")
    np.save(EMBEDDINGS_FILE, embeddings)

    print(f"Saving labels          -> {LABELS_FILE}")
    with open(LABELS_FILE, "w") as f:
        json.dump({
            "risk_labels":  risk_labels_list,
            "factor_lists": factor_lists,
        }, f, indent=2)

    float32_mb   = dim * len(embeddings) * 4 / 1e6
    turbovec_mb  = dim * len(embeddings) * 0.5 / 1e6   # 4-bit = 0.5 bytes per dim
    print(f"\nDone! {len(embeddings)} vectors, dim={dim}")
    print(f"  float32 FAISS would be: {float32_mb:.1f} MB")
    print(f"  turbovec (4-bit):        {turbovec_mb:.1f} MB")
    print(f"  Memory saving:           {float32_mb / turbovec_mb:.1f}x")


if __name__ == "__main__":
    build_vector_db()
