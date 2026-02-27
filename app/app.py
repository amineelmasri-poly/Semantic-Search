import streamlit as st
import psycopg2
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd
import logging
import json
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ---------------------------
# Core functions
# ---------------------------
def connect_to_db():
    """Connect to PostgreSQL database using Streamlit secrets."""
    try:
        conn = psycopg2.connect(
            host=st.secrets["postgres"]["localhost"],
            database=st.secrets["postgres"]["postgres"],
            user=st.secrets["postgres"]["postgres"],
            password=st.secrets["postgres"]["user"],
            port=st.secrets["postgres"]["5432"]
        )
        return conn
    except Exception as e:
        logging.error(f"Database connection failed: {e}")
        st.error(f"Failed to connect to the database: {e}")
        return None

@st.cache_resource
def load_model():
    logging.info("Loading SentenceTransformer model...")
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def generate_embedding(question: str) -> np.ndarray:
    model = load_model()
    return model.encode(question, normalize_embeddings=False).astype(np.float32)

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    denom = (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    if denom == 0:
        return 0.0
    return float(np.dot(vec1, vec2) / denom)

def _vecteur_to_numpy(vecteur_str: str) -> np.ndarray:
    s = vecteur_str.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    return np.fromstring(s, sep=",", dtype=np.float32)

def semantic_search(question: str, top_k: int = 3, use_mock: bool = False) -> list:
    if not question or not question.strip():
        return []

    # 1) Generate embedding for question
    curr_q_vec = generate_embedding(question)

    scored = []

    if use_mock:
        try:
            mock_path = os.path.join(os.path.dirname(__file__), "embeddings.json")
            with open(mock_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for row in data:
                texte_fragment = row.get("texte_fragment")
                vecteur_str = row.get("vecteur")
                if not vecteur_str:
                    continue
                v_vec = _vecteur_to_numpy(vecteur_str)
                if v_vec.shape[0] != curr_q_vec.shape[0]:
                    continue
                score = cosine_similarity(curr_q_vec, v_vec)
                scored.append((texte_fragment, score))
        except Exception as e:
            logging.error(f"Error reading mock database: {e}")
            raise e
    else:
        # Get fragments
        conn = connect_to_db()
        if not conn:
            raise RuntimeError("Could not connect to database for semantic search.")

        try:
            sql = "SELECT id, texte_fragment, vecteur FROM embeddings"
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()
                
                for _id, texte_fragment, vecteur in rows:
                    if not vecteur:
                        continue
                        
                    #Convert database vector string to numpy array
                    v_vec = _vecteur_to_numpy(vecteur)
                    
                    # Check dimensionality matches our 384 dim model
                    if v_vec.shape[0] != curr_q_vec.shape[0]:
                        continue
                    
                    # Calculate Cosine similarity
                    score = cosine_similarity(curr_q_vec, v_vec)
                    scored.append((texte_fragment, score))
        except Exception as e:
            logging.error(f"Error fetching from database: {e}")
            raise e
        finally:
            conn.close()

    #Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)

    #Return top_k
    return scored[:top_k]


# Build Streamlit UI

def main():
    st.set_page_config(page_title="Semantic Search - Bakery", page_icon="🍞")

    st.title("🔍 Semantic Search for Bakery Formulation")
    st.markdown("Ask about ingredients, enzymes, additives...")

    with st.expander("ℹ️ How does semantic search work?"):
        st.markdown("""
        **Semantic Search** finds results based on meaning rather than exact keyword matches:
        1. **Embedding**: Your question is mapped into a vector (`all-MiniLM-L6-v2`).
        2. **Retrieval**: The app queries a PostgreSQL database containing text fragments.
        3. **Matching**: We calculate the **Cosine Similarity** between your question's vector and the document vectors.
        """)

    st.divider()

    st.subheader("Try a search")

    # Add a toggle for mock DB
    use_mock = st.sidebar.checkbox("Use Mock Database (JSON)", value=True, help="Switch between PostgreSQL and local JSON data")

    example_questions = [
        "Select an example...",
        "Recommended dosage of alpha-amylase and xylanase?",
        "What are the benefits of ascorbic acid in bread?",
        "Typical usage of enzymes in pastry"
    ]
    selected_example = st.selectbox("Choose an example question:", example_questions)

    custom_question = st.text_input(
        "Or type your own question:",
        placeholder="e.g., Recommended dosage of alpha-amylase and xylanase?"
    )

    question = custom_question if custom_question else (selected_example if selected_example != "Select an example..." else None)

    if st.button("Search"):
        if question:
            with st.spinner(f"Generating embedding & searching {'JSON mock database' if use_mock else 'PostgreSQL database'}..."):
                try:
                    results = semantic_search(question, top_k=3, use_mock=use_mock)
                    
                    if not results:
                        st.warning("No results found or database empty.")
                    else:
                        st.success("Search complete!")
                        for i, (text, score) in enumerate(results, 1):
                            with st.container():
                                st.markdown(f"### Result {i}")
                                st.write(f"**Text:** {text}")
                                st.write(f"**Similarity:** {score:.2%}")
                                st.divider()
                except Exception as e:
                    st.error(f"An error occurred during search: {e}")
        else:
            st.warning("Please enter or select a question to search.")

if __name__ == "__main__":
    main()
