import pandas as pd
from pyvi import ViTokenizer
import re
import sys

# --- CONFIGURATION (Updated for 3000 articles) ---
INPUT_FILE = 'vnexpress_3000.csv'
OUTPUT_FILE = 'vnexpress_ready_3000.csv'

def clean_text(text):
    # Function to clean and tokenize Vietnamese text
    if not isinstance(text, str):
        return ""
    
    # 1. Remove URLs
    text = re.sub(r'http\S+', '', text)
    
    # 2. Lowercase
    text = text.lower()
    
    # 3. Tokenize (using PyVi library)
    # Example: "hoc sinh" -> "hoc_sinh"
    text_token = ViTokenizer.tokenize(text)
    
    return text_token

if __name__ == "__main__":
    # Fix encoding for Windows console output
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

    print(f">>> [STEP 2] PREPROCESSING DATA FOR PRINCESS...")
    print(f">>> Reading data from {INPUT_FILE}...")
    
    try:
        df = pd.read_csv(INPUT_FILE)
        print(f"-> Successfully loaded {len(df)} articles.")
    except Exception as e:
        print(f"Error loading file: {e}")
        exit()

    # --- NEW: DATA CLEANING (De-duplication) ---
    print(">>> Removing duplicates to ensure high-quality training data...")
    initial_count = len(df)
    # Drop rows with same title or same content
    df = df.drop_duplicates(subset=['title'])
    df = df.drop_duplicates(subset=['content'])
    final_count = len(df)
    print(f"-> Removed {initial_count - final_count} duplicate articles. Remaining: {final_count}")

    print(">>> Tokenizing text (This may take a minute)...")
    # Apply cleaning function to the 'content' column
    # We create 'content_clean' for training and keeping 'content' for display
    df['content_clean'] = df['content'].apply(clean_text)

    # Save to new file
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
    print(f">>> COMPLETED! Cleaned data saved to '{OUTPUT_FILE}'.")
    print(">>> Princess, you are now ready for [STEP 3: Training]! 💅")