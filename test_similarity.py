from src.embeddings import LocalEmbedder
from src.chunking import _dot

# Khởi tạo model
embedder = LocalEmbedder()

# Dataset test
pairs = [
    (1, "Sinh viên phải hoàn thành đủ tín chỉ để tốt nghiệp.",
        "Muốn ra trường, sinh viên cần tích lũy đủ tín chỉ.", "High"),

    (2, "Nhà trường tổ chức kỳ thi cuối kỳ.",
        "Hôm nay thời tiết rất đẹp.", "Low"),

    (3, "Hiệu trưởng do Hội đồng trường bổ nhiệm.",
        "Hội đồng trường có quyền bổ nhiệm Hiệu trưởng.", "High"),

    (4, "Sinh viên phải tuân thủ nội quy học tập.",
        "Thư viện có nhiều sách tham khảo.", "Low"),

    (5, "Trường đại học hoạt động theo mô hình phi lợi nhuận.",
        "Mô hình giáo dục không vì lợi nhuận được áp dụng tại trường.", "High"),
]

# Hàm đánh giá đúng/sai
def check_correct(pred, score, threshold=0.7):
    if pred == "High" and score >= threshold:
        return "✅"
    elif pred == "Low" and score < threshold:
        return "✅"
    return "❌"

# In bảng
print("| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |")
print("|------|-------------|-------------|---------|--------------|-------|")

for idx, a, b, pred in pairs:
    emb_a = embedder(a)
    emb_b = embedder(b)

    score = _dot(emb_a, emb_b)

    correct = check_correct(pred, score)

    print(f"| {idx} | {a} | {b} | {pred} | {score:.4f} | {correct} |")