import pandas as pd
from pyvi import ViTokenizer
import re

# --- CONFIGURATION ---
INPUT_FILE = 'vnexpress_1000.csv'
OUTPUT_FILE = 'vnexpress_ready.csv'

def clean_text(text):
    # Function to clean and tokenize Vietnamese text
    if not isinstance(text, str):
        return ""
    
    # 1. Remove URLs
    text = re.sub(r'http\S+', '', text)
    
    # 2. Lowercase
    text = text.lower()
    
    # 3. Tokenize (using PyVi library)
    # Example: "ha noi" -> "ha_noi"
    text_token = ViTokenizer.tokenize(text)
    
    return text_token

if __name__ == "__main__":
    print(f">>> Reading data from {INPUT_FILE}...")
    
    try:
        df = pd.read_csv(INPUT_FILE)
        print(f"-> Successfully loaded {len(df)} articles.")
    except Exception as e:
        print(f"Error loading file: {e}")
        exit()

    print(">>> Processing text (Tokenizing)... This may take a few seconds.")
    # Apply cleaning function to the 'content' column
    df['content_clean'] = df['content'].apply(clean_text)

    # Save to new file
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
    print(f">>> COMPLETED! Cleaned data saved to '{OUTPUT_FILE}'.")