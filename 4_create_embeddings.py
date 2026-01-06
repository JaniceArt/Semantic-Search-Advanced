import torch
import pandas as pd
from sentence_transformers import SentenceTransformer
import os
import sys

# --- CONFIGURATION ---
# Ensure this folder contains the unzipped files from Google Colab
MODEL_PATH = './vietnamese-sbert-ngothuthao' 
INPUT_FILE = 'vnexpress_ready_3000.csv'
OUTPUT_FILE = 'corpus_embeddings_3000.pt'

def main():
    # Force CPU usage to prevent Windows DLL initialization errors (WinError 1114)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    # Configure terminal for UTF-8 to handle Vietnamese characters in logs
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

    print(f"Checking for model at: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model directory '{MODEL_PATH}' not found. Please unzip your Colab model here.")
        return

    # Load the fine-tuned SBERT model
    print("Loading SentenceTransformer model...")
    model = SentenceTransformer(MODEL_PATH)
    
    # Load the preprocessed dataset
    print(f"Loading dataset from: {INPUT_FILE}")
    try:
        df = pd.read_csv(INPUT_FILE)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    # Verify required column exists
    if 'content_clean' not in df.columns:
        print("Error: Missing 'content_clean' column. Run step 2 again.")
        return
        
    # Prepare text list for encoding
    documents = df['content_clean'].fillna("").astype(str).tolist()
    
    print(f"Encoding {len(documents)} articles into vector space. This may take a few minutes...")
    
    # Generate embeddings using the Siamese network architecture
    embeddings = model.encode(
        documents, 
        convert_to_tensor=True, 
        show_progress_bar=True,
        batch_size=32
    )
    
    # Save the resulting tensor for the search application
    print(f"Saving embeddings to: {OUTPUT_FILE}")
    torch.save(embeddings, OUTPUT_FILE)
    print("Process completed successfully.")

if __name__ == "__main__":
    main()