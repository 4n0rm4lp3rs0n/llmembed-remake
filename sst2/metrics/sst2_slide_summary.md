# Kết quả tái hiện LLMEmbed Strategy 15 — SST2

- Tập dữ liệu: 67349 train / 872 test / 2 lớp.
- Seed 42, sigma 0.2; 50 và 100 epochs là hai lần train riêng.
- CARP: tham khảo paper, không benchmark tại Kaggle.

| Epoch | Accuracy Kaggle | Macro-F1 | Weighted-F1 | Thời gian train+eval (s) | Nguồn |
|---|---:|---:|---:|---:|---|
| 50 | 0.9461 | 0.9461 | 0.9461 | 210.6992 | chạy lại checkpoint + test embeddings |
| 100 | 0.9415 | 0.9415 | 0.9415 | 414.5567 | chạy lại checkpoint + test embeddings |

## Tính đầy đủ của artifacts
- E50 predictions.csv: Đã xuất
- E50 confusion.csv: Đã xuất
- E50 per_class.csv: Đã xuất
- E50 training_history.csv: Đã xuất
- E100 predictions.csv: Đã xuất
- E100 confusion.csv: Đã xuất
- E100 per_class.csv: Đã xuất
- E100 training_history.csv: Đã xuất

## Giới hạn
- Dataset công khai có thể không trùng chính xác preprocessing của paper.
- Chưa có nhiều seed; runtime Kaggle không cùng scope với A100 paper.
- Embeddings/pretrained weights không nằm trong gói hình và bảng.
