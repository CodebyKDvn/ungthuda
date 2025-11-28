import os
import io
import base64
import numpy as np
import time
from dotenv import load_dotenv

# Flask & Web
from flask import Flask, render_template, request, jsonify, session

# AI & Torch
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# GenAI & RAG Tools
import google.generativeai as genai
import PyPDF2
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. CẤU HÌNH HỆ THỐNG ---
load_dotenv() # Load .env

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.getenv("SECRET_KEY", "skinguard_secret_dev_key")
app.config["SESSION_TYPE"] = "filesystem"

# Cấu hình Gemini
GENAI_KEY = os.getenv("GOOGLE_API_KEY") # Em nhớ đặt tên biến này trong .env
if GENAI_KEY:
    genai.configure(api_key=GENAI_KEY)
else:
    print("⚠️ CẢNH BÁO: Chưa có GOOGLE_API_KEY trong file .env")

# --- 2. CẤU HÌNH CLASS & MODEL ---
# Danh sách 8 lớp bệnh (Phải khớp thứ tự lúc train model)
CLASSES = [
    "ak - Dày sừng quang hóa (Actinic Keratosis)",
    "bcc - Ung thư biểu mô tế bào đáy (Basal Cell Carcinoma)",
    "bkl - Tổn thương lành tính (Benign Keratosis)",
    "df - U xơ da (Dermatofibroma)",
    "mel - Ung thư hắc tố (Melanoma)",
    "nv - Nốt ruồi lành tính (Melanocytic Nevi)",
    "scc - Ung thư biểu mô tế bào vảy (Squamous Cell Carcinoma)",
    "vasc - Tổn thương mạch máu (Vascular Lesions)"
]

# Các mã bệnh nguy hiểm để tính điểm rủi ro
# Lưu ý: Các mã này phải khớp với phần đầu của string trong CLASSES (ví dụ 'ak', 'mel')
MALIGNANT_CODES = ['ak', 'bcc', 'mel', 'scc']

# Transform ảnh (Resize 300x300 như em train)
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Setup Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 3. LOAD MODEL (CÓ CHẾ ĐỘ GIẢ LẬP) ---
model = None

def init_model():
    print("🏗️ Đang khởi tạo kiến trúc EfficientNet-B0...")
    try:
        # Load kiến trúc
        net = models.efficientnet_b0(weights=None)
        # Sửa lớp cuối thành 8 outputs
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(CLASSES))
        
        # Đường dẫn model
        MODEL_PATH = "Mo_Hinh/best_effb0_advanced.pth"
        
        if os.path.exists(MODEL_PATH):
            state = torch.load(MODEL_PATH, map_location=device)
            net.load_state_dict(state)
            net.to(device)
            net.eval()
            print(f"✅ Đã load weights thành công từ: {MODEL_PATH}")
            return net
        else:
            print(f"⚠️ KHÔNG TÌM THẤY FILE: {MODEL_PATH}")
            print("ℹ️ Chuyển sang chế độ GIẢ LẬP (Simulation Mode) để test giao diện.")
            return None
    except Exception as e:
        print(f"❌ Lỗi khi khởi tạo model: {e}")
        return None

model = init_model()

# --- 4. DỮ LIỆU TƯ VẤN (TREATMENT) ---
def get_treatment_plan(full_label):
    # Lấy mã ngắn (ví dụ "ak - ..." -> lấy "ak")
    key = full_label.split(' - ')[0].lower().strip()
    
    plans = {
        'ak': "<strong>Dày sừng quang hóa (Tiền ung thư):</strong><br>- Nguy cơ chuyển biến thành ung thư biểu mô tế bào vảy.<br>- <strong>Điều trị:</strong> Áp lạnh nitơ lỏng, kem bôi (5-FU, Imiquimod) hoặc liệu pháp quang động.",
        'bcc': "<strong>Ung thư tế bào đáy:</strong><br>- Loại ung thư da phổ biến nhất, hiếm khi di căn nhưng xâm lấn tại chỗ.<br>- <strong>Điều trị:</strong> Phẫu thuật cắt bỏ, phẫu thuật Mohs, nạo và đốt điện.",
        'bkl': "<strong>Dày sừng tiết bã (Lành tính):</strong><br>- Thường gặp ở người lớn tuổi, không nguy hiểm.<br>- <strong>Điều trị:</strong> Không cần thiết trừ khi gây ngứa hoặc thẩm mỹ. Có thể đốt laser hoặc áp lạnh.",
        'df': "<strong>U xơ da (Lành tính):</strong><br>- Nốt cứng nhỏ dưới da, thường do côn trùng cắn hoặc chấn thương nhỏ.<br>- <strong>Điều trị:</strong> Thường không cần, có thể phẫu thuật nếu đau.",
        'mel': "<strong>Ung thư hắc tố (Melanoma) - RẤT NGUY HIỂM:</strong><br>- Có khả năng di căn xa nhanh chóng.<br>- <strong>Hành động:</strong> Đến bệnh viện ung bướu/da liễu NGAY LẬP TỨC để sinh thiết và phẫu thuật diện rộng.",
        'nv': "<strong>Nốt ruồi lành tính:</strong><br>- Không cần điều trị.<br>- <strong>Lưu ý:</strong> Theo dõi quy tắc ABCDE. Nếu thấy thay đổi kích thước/màu sắc, hãy đi khám.",
        'scc': "<strong>Ung thư tế bào vảy:</strong><br>- Có thể di căn nếu không điều trị sớm.<br>- <strong>Điều trị:</strong> Phẫu thuật cắt bỏ rộng, xạ trị nếu cần.",
        'vasc': "<strong>Tổn thương mạch máu:</strong><br>- Thường là u máu lành tính (cherry angioma).<br>- <strong>Điều trị:</strong> Laser mạch máu nếu muốn thẩm mỹ."
    }
    return plans.get(key, "Vui lòng tham khảo ý kiến bác sĩ chuyên khoa để có chẩn đoán chính xác nhất.")

# --- 5. HỆ THỐNG RAG (CHAT VỚI PDF) ---
class RAGSystem:
    def __init__(self, doc_folder="docs"):
        self.chunks = []
        self.embeddings = None
        self.load_data(doc_folder)

    def load_data(self, folder):
        if not os.path.exists(folder):
            print(f"ℹ️ Thư mục '{folder}' không tồn tại. Bỏ qua RAG.")
            return
            
        print("📚 Đang load tài liệu PDF...")
        all_text = []
        for fname in os.listdir(folder):
            if fname.lower().endswith(".pdf"):
                try:
                    path = os.path.join(folder, fname)
                    reader = PyPDF2.PdfReader(path)
                    text = "".join([p.extract_text() or "" for p in reader.pages])
                    if text:
                        # Cắt nhỏ văn bản (Chunking)
                        chunk_size = 1000
                        for i in range(0, len(text), chunk_size):
                            piece = text[i:i+chunk_size]
                            self.chunks.append({"text": piece, "source": fname})
                except Exception as e:
                    print(f"Lỗi đọc file {fname}: {e}")
        
        # Thêm kiến thức mặc định nếu không có PDF
        if not self.chunks:
            print("⚠️ Không tìm thấy PDF. Thêm kiến thức mặc định...")
            default_knowledge = [
                {"text": "Quy tắc ABCDE để phát hiện melanoma: Asymmetry (Bất đối xứng), Border (Bờ viền không đều), Color (Màu sắc đa dạng), Diameter (Đường kính > 6mm), Evolving (Sự thay đổi theo thời gian)", "source": "default"},
                {"text": "Ung thư da bao gồm: Melanoma (nguy hiểm nhất), Basal Cell Carcinoma (phổ biến nhưng lành tính), Squamous Cell Carcinoma (nguy hiểm trung bình)", "source": "default"},
                {"text": "Phòng ngừa ung thư da: Sử dụng kem chống nắng SPF 50+, tránh nắng từ 10h sáng đến 4h chiều, mặc quần áo che phủ, kiểm tra nốt ruồi định kỳ", "source": "default"}
            ]
            self.chunks.extend(default_knowledge)
        
        if self.chunks and GENAI_KEY:
            try:
                # Tạo embedding vector cho các đoạn văn
                texts = [c["text"] for c in self.chunks]
                # Lưu ý: batch size lớn có thể bị limit, đây demo đơn giản
                resp = genai.embed_content(model="models/text-embedding-004", content=texts)
                self.embeddings = np.array(resp['embedding'])
                print(f"✅ Đã index {len(self.chunks)} đoạn văn bản.")
            except Exception as e:
                print(f"❌ Lỗi tạo Embedding: {e}")                 

    def retrieve(self, query, top_k=2):
        if not self.chunks or self.embeddings is None:
            return ""
        try:
            q_emb = genai.embed_content(model="models/embedding-004", content=query)['embedding']
            q_emb = np.array(q_emb).reshape(1, -1)
            sims = cosine_similarity(q_emb, self.embeddings)[0]
            # Lấy top K đoạn giống nhất
            indices = np.argsort(sims)[::-1][:top_k]
            context = "\n".join([f"[Nguồn: {self.chunks[i]['source']}] {self.chunks[i]['text']}" for i in indices])
            return context
        except:
            return ""

# Khởi tạo RAG (Load lúc chạy server)
rag = RAGSystem()

# --- 6. ROUTES ---

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ABCDE")
def ABCDE():
    return render_template("ABCDE.html")

@app.route("/melanoma")
def melanoma():
    return render_template("Melanoma.html")

@app.route("/knownledge")
def knowledge():
    return render_template("ten-knowledge.html")

@app.route("/kem")
def kem():
    return render_template("kem.html")

@app.route("/LD")
def LD():
    return render_template("LD.html")

@app.route("/mohs")
def mohs():
    return render_template("mohs.html")

@app.route("/pbiet")
def pbiet():
    return render_template("pbiet.html")

@app.route("/tdoi")
def tdoi():
    return render_template("tdoi.html")

@app.route("/ungthudanguoiviet")
def ungthudanguoiviet():
    return render_template("uthudangviet.html")

@app.route("/xtri")
def xtri():
    return render_template("xtri.html")

@app.route("/phongngua")
def pngua():
    return render_template("pngua.html")
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_msg = data.get("message", "")
    
    # Lấy lịch sử chat từ session
    history = session.get("chat_history", [])
    
    # RAG Retrieve
    context_info = rag.retrieve(user_msg)
    
    # Prompt Engineering
    system_prompt = f"""
    Bạn là SkinGuard AI, trợ lý bác sĩ da liễu.
    Dựa vào thông tin sau để trả lời (nếu có):
    {context_info}
    
    Lịch sử chat:
    {history[-3:]}
    
    Câu hỏi: {user_msg}
    Trả lời ngắn gọn, thân thiện, dễ hiểu. Nếu không biết, hãy khuyên đi khám bác sĩ.
    """
    
    try:
        model_gemini = genai.GenerativeModel("gemini-2.0-flash-lite") # Hoặc 1.5-flash
        response = model_gemini.generate_content(system_prompt)
        bot_reply = response.text
    except Exception as e:
        bot_reply = "Xin lỗi, server AI đang quá tải. Em hãy thử lại sau nhé."
        print(f"Gemini Error: {e}")

    # Lưu history
    history.append(f"User: {user_msg}")
    history.append(f"AI: {bot_reply}")
    session["chat_history"] = history[-10:] # Chỉ giữ 10 câu gần nhất
    
    return jsonify({"response": bot_reply})

@app.route("/reset", methods=["POST"])
def reset():
    session.pop("chat_history", None)
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Không tìm thấy ảnh"}), 400
    
    file = request.files["image"]
    
    try:
        # Xử lý ảnh
        img = Image.open(file).convert("RGB")
        
        # --- LOGIC DỰ ĐOÁN ---
        if model:
            # Chế độ thật
            img_t = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = model(img_t)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        else:
            # Chế độ giả lập (Mock) - Random kết quả để test UI
            time.sleep(1) # Delay tí cho giống thật
            probs = np.random.dirichlet(np.ones(8), size=1)[0]
            
        # --- XỬ LÝ KẾT QUẢ ---
        # 1. Top 1
        top1_idx = np.argmax(probs)
        top1_full_label = CLASSES[top1_idx]
        top1_short_code = top1_full_label.split(' - ')[0].lower()
        
        # 2. Top 3
        top3_indices = np.argsort(probs)[::-1][:3]
        top3_data = []
        for i in top3_indices:
            top3_data.append({
                "label": CLASSES[i],
                "score": f"{probs[i]*100:.1f}%"
            })
            
        # 3. Tính Risk Score (Tổng % các bệnh ác tính)
        malignant_score = 0.0
        for i, cls in enumerate(CLASSES):
            code = cls.split(' - ')[0].lower()
            if code in MALIGNANT_CODES:
                malignant_score += probs[i]
        
        # Logic hiển thị nhãn
        is_high_risk = malignant_score > 0.20 # Ngưỡng 20% là cảnh báo
        risk_label = "⚠️ NGUY CƠ CAO" if is_high_risk else "✅ KHẢ NĂNG LÀNH TÍNH"
        risk_color = "red" if is_high_risk else "green"
        
        return jsonify({
            "top1_label": top1_full_label,
            "risk_label": risk_label,
            "risk_color": risk_color,
            "malignant_score": f"{malignant_score*100:.1f}%",
            "top3": top3_data,
            "treatment": get_treatment_plan(top1_full_label)
        })

    except Exception as e:
        print(f"Lỗi Predict: {e}")
        return jsonify({"error": "Lỗi xử lý hình ảnh"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)