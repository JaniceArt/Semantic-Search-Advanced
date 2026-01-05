import os
# --- FIX FOR WINERROR 1114 (ACER NITRO 5) ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch

import pandas as pd
from sentence_transformers import SentenceTransformer
import torch
import time

# --- CONFIGURATION ---
INPUT_FILE = 'vnexpress_ready.csv'
OUTPUT_FILE = 'corpus_embeddings.pt' # File to save vectors
MODEL_NAME = 'keepitreal/vietnamese-sbert'

def create_embeddings():
    print(">>> [STEP 1/3] Loading AI Model...")
    model = SentenceTransformer(MODEL_NAME)
    
    print(f">>> [STEP 2/3] Reading data from {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE)
        # Handle NaN values just in case
        df['content_clean'] = df['content_clean'].fillna("")
        texts = df['content_clean'].tolist()
    except Exception as e:
        print(f"ERROR: Could not read file. Details: {e}")
        exit()
        
    print(f">>> [STEP 3/3] Calculating embeddings for {len(texts)} articles...")
    start_time = time.time()
    
    # Convert text to vector tensor
    embeddings = model.encode(texts, convert_to_tensor=True)
    
    print(f"-> Done in {time.time() - start_time:.2f} seconds.")
    
    # Save to disk
    print(f">>> Saving to '{OUTPUT_FILE}'...")
    torch.save(embeddings, OUTPUT_FILE)
    print(">>> COMPLETED! You can now run '3b_search_fast.py'.")

if __name__ == "__main__":
    create_embeddings()