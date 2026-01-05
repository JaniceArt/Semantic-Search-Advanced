import os
# --- FIX FOR WINERROR 1114 (MANDATORY) ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch

import pandas as pd
from sentence_transformers import SentenceTransformer, util
import time

# --- CONFIGURATION ---
DATA_FILE = 'vnexpress_ready.csv'       # Contains Title & Link
EMBEDDING_FILE = 'corpus_embeddings.pt' # Contains Vectors (Created by 3a)
MODEL_NAME = 'keepitreal/vietnamese-sbert'

def load_system():
    print("=========================================")
    print("      SEMANTIC SEARCH ENGINE (v1.0)      ")
    print("=========================================")
    
    print("[1/3] Loading AI Model...")
    model = SentenceTransformer(MODEL_NAME)
    
    print(f"[2/3] Loading pre-computed embeddings from '{EMBEDDING_FILE}'...")
    if not os.path.exists(EMBEDDING_FILE):
        print(f"ERROR: File '{EMBEDDING_FILE}' not found.")
        print("Please run '3a_create_embeddings.py' first!")
        exit()
        
    corpus_embeddings = torch.load(EMBEDDING_FILE)
    
    print(f"[3/3] Loading article metadata from '{DATA_FILE}'...")
    df = pd.read_csv(DATA_FILE)
    
    print("\n>>> SYSTEM READY! WAITING FOR INPUT... <<<")
    return model, corpus_embeddings, df

def search(query, model, corpus_embeddings, df):
    # Encode query to vector
    query_embedding = model.encode(query, convert_to_tensor=True)
    
    # Calculate Cosine Similarity
    cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
    
    # Get Top 3 results
    top_results = torch.topk(cos_scores, k=3)
    
    print(f"\n--- TOP RESULTS FOR: '{query}' ---")
    for score, idx in zip(top_results[0], top_results[1]):
        idx = int(idx)
        print(f"[Score: {score:.4f}]")
        print(f"Title: {df.iloc[idx]['title']}")
        print(f"Link:  {df.iloc[idx]['link']}")
        print("-" * 50)

if __name__ == "__main__":
    # Initialize system once
    model, corpus_embeddings, df = load_system()
    
    # Search loop
    while True:
        try:
            user_query = input("\n>>> Enter your query (or type 'exit' to quit): ")
            
            if user_query.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
            
            if not user_query.strip():
                continue

            start_time = time.time()
            search(user_query, model, corpus_embeddings, df)
            print(f"(Search time: {time.time() - start_time:.4f} seconds)")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break