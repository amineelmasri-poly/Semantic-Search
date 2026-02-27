import os
import numpy as np
import psycopg2


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

def _vecteur_to_numpy(vecteur_str: str) -> np.ndarray:
 
    s = vecteur_str.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]  # remove brackets
    # np.fromstring parses comma-separated floats efficiently
    arr = np.fromstring(s, sep=",", dtype=np.float32)
    return arr

def semantic_search(question: str, top_k: int = 3):

    if not question or not question.strip():
        return []

    # Generate embedding for question
    model = load_model()  # cached Streamlit resource
    q_vec = model.encode(question, normalize_embeddings=False).astype(np.float32)

    # Get all fragments from database
    conn_str = os.getenv("DATABASE_URL")
    if not conn_str:
        raise RuntimeError('DATABASE_URL env var is not set (e.g. "postgresql://user:pass@host:5432/db").')

    sql = "SELECT id, texte_fragment, vecteur FROM embeddings"

    scored = []
    with psycopg2.connect(conn_str) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            for _id, texte_fragment, vecteur in cur.fetchall():
                # Convert vecteur from string to numpy array
                # DB stores as '[0.1, 0.2, ...]'
                v_vec = _vecteur_to_numpy(vecteur)

                # (optional) sanity check for this model/table
                if v_vec.shape[0] != q_vec.shape[0]:
                    # Skip incompatible rows
                    continue

                # Calculate cosine similarity
                score = _cosine_similarity(q_vec, v_vec)
                scored.append((texte_fragment, score))

    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top_k
    return scored[:top_k]