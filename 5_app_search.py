import os
import sys

# --- PRE-IMPORT CONFIGURATION ---
# Block DLL errors before loading libraries
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

try:
    import streamlit as st
    import torch
    import pandas as pd
    from sentence_transformers import SentenceTransformer, util
except Exception as e:
    print(f"Import Error: {e}")
    sys.exit(1)

# --- SYSTEM CONFIGURATION ---
MODEL_PATH = './vietnamese-sbert-ngothuthao'
DATA_FILE = 'vnexpress_ready_3000.csv'
EMBEDDING_FILE = 'corpus_embeddings_3000.pt'

def load_resources():
    """Load model, dataset, and pre-computed embeddings."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(EMBEDDING_FILE):
        return None, None, None
        
    model = SentenceTransformer(MODEL_PATH)
    # Load embeddings to CPU to avoid memory conflicts
    corpus_embeddings = torch.load(EMBEDDING_FILE, map_location=torch.device('cpu'))
    df = pd.read_csv(DATA_FILE)
    return model, corpus_embeddings, df

def main():
    st.set_page_config(page_title="Semantic Search AI", page_icon="🔎", layout="wide")
    
    st.title("🔎 Advanced Vietnamese Semantic Search")
    st.markdown("---")

    # Resource Loading
    model, corpus_embeddings, df = load_resources()
    
    if model is None:
        st.error("Required files missing. Please ensure Step 4 (Embedding Generation) is complete.")
        return

    # Search Section
    query = st.text_input("Enter your search query:", placeholder="e.g., Sự phát triển của trí tuệ nhân tạo tại Việt Nam")
    
    top_k = st.slider("Number of results:", min_value=1, max_value=10, value=5)

    if query:
        with st.spinner("Searching through 3,000 articles..."):
            # Encode query into the same vector space as the corpus
            query_embedding = model.encode(query, convert_to_tensor=True)
            
            # Compute Cosine Similarity between query and all articles
            cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
            
            # Retrieve top matching results
            top_results = torch.topk(cos_scores, k=top_k)
            
            st.success(f"Found {top_k} relevant articles:")
            
            for score, idx in zip(top_results[0], top_results[1]):
                article = df.iloc[int(idx)]
                
                with st.container():
                    col1, col2 = st.columns([0.85, 0.15])
                    with col1:
                        st.subheader(f"📰 {article['title']}")
                    with col2:
                        st.metric("Similarity", f"{score:.4f}")
                        
                    st.write(f"**Source:** [VnExpress Link]({article['link']})")
                    # Display snippet of the original content
                    st.write(f"**Preview:** {str(article['content'])[:400]}...")
                    st.markdown("---")

if __name__ == "__main__":
    main()