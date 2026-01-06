# 1. Cài đặt thư viện (Chạy dòng này nếu chưa cài)
!pip install sentence-transformers pyvi pandas -q

# 2. Khai báo các thư viện cần thiết
import os
import pandas as pd
from sentence_transformers import SentenceTransformer, InputExample, losses, models
from torch.utils.data import DataLoader

# 3. Cấu hình file (Nhớ tải file vnexpress_ready_3000.csv lên Colab nhé!)
INPUT_FILE = 'vnexpress_ready_3000.csv'  
OUTPUT_PATH = './vietnamese-sbert-ngothuthao'
BASE_MODEL = 'vinai/phobert-base' 

def train():
    print(">>> [STEP 3] TRAINING STARTED ON COLAB...")
    
    # Kiểm tra xem công chúa đã tải file lên chưa
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: Không tìm thấy file {INPUT_FILE}!")
        print(">>> Bạn hãy nhấn vào biểu tượng Thư mục bên trái và kéo thả file vào nhé!")
        return

    # Load dữ liệu
    df = pd.read_csv(INPUT_FILE)
    df = df.dropna(subset=['title', 'content_clean'])
    
    # Chuẩn bị dữ liệu theo bài báo D19-1410
    train_examples = []
    for _, row in df.iterrows():
        train_examples.append(InputExample(texts=[str(row['title']), str(row['content_clean'])[:250]]))
    
    # Dựng cấu trúc Siamese Network
    word_embedding_model = models.Transformer(BASE_MODEL, max_seq_length=128)
    pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
    model = SentenceTransformer(modules=[word_embedding_model, pooling_model])

    # Loss function xịn nhất
    train_loss = losses.MultipleNegativesRankingLoss(model)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=32) # Colab mạnh nên để 32 luôn ạ
    
    # Bắt đầu luyện AI
    print(">>> AI is learning... Please wait, Princess!")
    model.fit(train_objectives=[(train_dataloader, train_loss)],
              epochs=1,
              warmup_steps=100,
              output_path=OUTPUT_PATH,
              show_progress_bar=True)
    
    print(f"\n>>> ✅ COMPLETED! Model saved at: {OUTPUT_PATH}")
    print(">>> Giờ bạn có thể tải folder này về máy rồi ạ!")

# Chạy lệnh train
if __name__ == "__main__":
    train()