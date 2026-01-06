import os
import torch
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import sys

# --- FIX LỖI HIỂN THỊ TIẾNG VIỆT TRÊN TERMINAL ---
try: sys.stdout.reconfigure(encoding='utf-8')
except: pass

# --- CẤU HÌNH ĐƯỜNG DẪN TƯƠNG ĐỐI ---
# Vì các file nằm cùng thư mục nên chỉ cần gọi tên folder thôi ạ
MODEL_PATH = './vietnamese-sbert-ngothuthao'
DATA_FILE = 'vnexpress_ready_3000.csv'

def evaluate_accuracy():
    print(">>> Phase 1: Checking resources...")
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Không tìm thấy folder model tại {MODEL_PATH}")
        return
    if not os.path.exists(DATA_FILE):
        print(f"❌ Error: Không tìm thấy file dữ liệu {DATA_FILE}")
        return

    # Load Model
    print(">>> Phase 2: Loading SBERT Model (PhoBERT-based)...")
    model = SentenceTransformer(MODEL_PATH)
    
    # Load 100 bài đầu tiên để test độ thông minh
    df = pd.read_csv(DATA_FILE).head(100)
    
    print(">>> Phase 3: Encoding content database...")
    # Biến nội dung 100 bài báo thành vector
    content_embeddings = model.encode(df['content_clean'].astype(str).tolist(), convert_to_tensor=True)
    
    total_mrr = 0.0
    hit_at_1 = 0
    hit_at_5 = 0
    
    print(">>> Phase 4: Running retrieval test (Title -> Content)...")
    for i, row in df.iterrows():
        # Dùng Title làm câu hỏi
        query_text = str(row['title'])
        query_embedding = model.encode(query_text, convert_to_tensor=True)
        
        # Tính toán độ tương đồng Cosine
        cos_scores = util.cos_sim(query_embedding, content_embeddings)[0]
        
        # Lấy Top 5 bài báo có điểm cao nhất
        top_results = torch.topk(cos_scores, k=5)
        top_indices = top_results.indices.tolist()
        
        # Tính toán MRR và Hit Rate
        if i in top_indices:
            rank = top_indices.index(i) + 1
            total_mrr += (1.0 / rank)
            hit_at_5 += 1
            if rank == 1:
                hit_at_1 += 1

    # BÁO CÁO KẾT QUẢ
    num_tests = len(df)
    print("\n" + "⭐" * 15 + " EVALUATION REPORT " + "⭐" * 15)
    print(f"Tested Samples:    {num_tests}")
    print(f"Top-1 Accuracy:    {hit_at_1/num_tests:.2%}")
    print(f"Hit Rate @5:       {hit_at_5/num_tests:.2%}")
    print(f"Mean RR (MRR):     {total_mrr/num_tests:.4f}")
    print("⭐" * 49)
    print("Interpretation: High MRR means the model understands Vietnamese semantics perfectly!")

if __name__ == "__main__":
    evaluate_accuracy()