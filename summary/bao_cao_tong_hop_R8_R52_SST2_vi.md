# BÁO CÁO TỔNG HỢP LLMEmbed Strategy 15 — R8, R52, SST-2

## 1. Bảng kết quả
Ưu tiên đo lại checkpoint khi có embeddings; nếu thiếu, khôi phục Accuracy và F1 được ghi trong phần evaluate cuối của training log. Cột nguồn phân biệt hai trường hợp. Số liệu paper là tham chiếu Table 2; dấu '—' là chưa có số đo.

| Dataset | Epoch | Accuracy paper | Accuracy Kaggle | Macro-F1 | F1 Score từ log (SST-2) | Weighted-F1 | Train+Eval (s) | Δ Accuracy (pp) | Nguồn chỉ số | Trạng thái |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| R8 | 50 | 98.22% | 95.93% | 0.6962 | — | 0.9510 | 36.52 | -2.29 | chạy lại checkpoint + test embeddings | Đã đánh giá |
| R8 | 100 | 98.22% | 97.30% | 0.8049 | — | 0.9709 | 69.40 | -0.92 | chạy lại checkpoint + test embeddings | Đã đánh giá |
| R52 | 50 | 95.68% | 74.30% | 0.0504 | — | 0.6824 | 37.96 | -21.38 | chạy lại checkpoint + test embeddings | Đã đánh giá |
| R52 | 100 | 95.68% | 81.78% | 0.0847 | — | 0.7620 | 69.60 | -13.90 | chạy lại checkpoint + test embeddings | Đã đánh giá |
| SST2 | 50 | 95.76% | 94.61% | 0.9461 | — | 0.9461 | 210.70 | -1.15 | chạy lại checkpoint + test embeddings | Đã đánh giá |
| SST2 | 100 | 95.76% | 94.15% | 0.9415 | — | 0.9415 | 414.56 | -1.61 | chạy lại checkpoint + test embeddings | Đã đánh giá |

## 2. Thời gian CARP và LLMEmbed trong paper (A100)
Số liệu theo Table 3, *không phải* benchmark CARP chạy trên Kaggle T4:

| Dataset | CARP (paper) | LLMEmbed (paper) | LLMEmbed/CARP (%) |
|---|---:|---:|---:|
| R8 | 40:08:47 | 00:15:54 | 0.66% |
| R52 | 44:56:23 | 00:18:45 | 0.70% |
| SST-2 | 79:31:09 | 00:22:11 | 0.46% |
| AGNews | 231:50:03 | 01:07:11 | 0.48% |
| MR | 181:33:06 | 06:22:21 | 3.51% |

## 3. Phân tích bổ sung cho slide
- Biểu đồ Accuracy Kaggle − paper (đơn vị điểm phần trăm).
- F1 từng lớp và 15 lớp có F1 thấp nhất chỉ có khi còn test embeddings để chạy lại checkpoint.
- Confusion Matrix và phân phối nhãn (các phần trước của notebook).
- Thời gian CARP/LLMEmbed paper (A100) và Train+Eval Kaggle (T4) ở hai hình riêng.
- Nếu thiếu embeddings, chỉ lấy Accuracy / Macro-F1 / F1 Score từ log và ghi nguồn; không giả lập Weighted-F1 hay confusion matrix.

## 4. Giới hạn
- R8/R52 Reuters từ nguồn công khai đã tiền xử lý, chưa xác nhận trùng dữ liệu gốc trong paper.
- SST-2 dùng GLUE validation làm tập đánh giá (không phải hidden test).
- Kết quả từ một số runs cố định, chưa báo cáo trung bình/độ lệch chuẩn qua nhiều seeds.
- CARP chỉ là kết quả tham chiếu trong paper, không thực thi trên hai T4.
- Runtime Kaggle lấy từ metadata từng run và có thể thiếu extraction/model load/download.

## 5. Nguồn
- LLMEmbed (ACL 2024): https://aclanthology.org/2024.acl-long.433/
- Source commit: 996c2c9d8425d4be7953c2c0257de0217a2edac7
