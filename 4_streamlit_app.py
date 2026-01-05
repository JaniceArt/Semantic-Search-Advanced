import os
# --- FIX FOR WINERROR 1114 (MANDATORY) ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch

import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import time

# --- CONFIGURATION ---
DATA_FILE = 'vnexpress_ready.csv'
EMBEDDING_FILE = 'corpus_embeddings.pt'
MODEL_NAME = 'keepitreal/vietnamese-sbert'

# --- PAGE SETUP ---
st.set_page_config(
    page_title="AI Search Engine",
    page_icon="✨",
    layout="centered"
)

# --- LOAD SYSTEM (CACHED) ---
@st.cache_resource
def load_system():
    print(">>> LOADING MODEL & DATA...")
    model = SentenceTransformer(MODEL_NAME)
    
    if not os.path.exists(EMBEDDING_FILE):
        st.error(f"File '{EMBEDDING_FILE}' not found! Please run '3a' first.")
        return None, None, None
        
    corpus_embeddings = torch.load(EMBEDDING_FILE)
    df = pd.read_csv(DATA_FILE)
    print(">>> SYSTEM READY!")
    return model, corpus_embeddings, df

model, corpus_embeddings, df = load_system()

# --- UI DESIGN ---
st.title("✨ AI Semantic Search ✨")
st.markdown("Enter your query below to search through **VnExpress** archives.")

# Search Bar
query = st.text_input("🔍 Search Query:", placeholder="Type something... (e.g., 'Công nghệ mới', 'Tương lai AI')")

# Search Logic
if query:
    if model is None:
        st.error("System not loaded properly.")
    else:
        t0 = time.time()
        
        # 1. Encode
        query_embedding = model.encode(query, convert_to_tensor=True)
        
        # 2. Compare
        cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
        
        # 3. Top Results
        top_results = torch.topk(cos_scores, k=5) # Get top 5 results
        
        st.success(f"Done in {time.time() - t0:.4f} seconds!")
        st.markdown("---")

        # Display Results
        for score, idx in zip(top_results[0], top_results[1]):
            idx = int(idx)
            article = df.iloc[idx]
            
            # Card UI
            with st.container():
                st.subheader(f"📰 {article['title']}")
                st.caption(f"🎯 Relevance Score: {score:.4f}")
                st.markdown(f"**Snippet:** {str(article['content_clean'])[:200]}...")
                st.markdown(f"[👉 Read full article]({article['link']})")
                st.divider()