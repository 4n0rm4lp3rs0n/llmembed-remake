# BÁO CÁO THỰC NGHIỆM — LLMEmbed Strategy 15 trên R8

## 1. Mục tiêu và thiết lập
- Tái hiện Strategy 15 sử dụng embeddings từ LLaMA2-7B-Chat, BERT-large và RoBERTa-large.
- Bộ dữ liệu R8: 5,485 mẫu huấn luyện, 2,189 mẫu đánh giá, 8 lớp.
- Nguồn dữ liệu: Reuters công khai đã tiền xử lý; chưa xác minh giống hoàn toàn dữ liệu trong paper.
- Phiên bản mã nguồn tác giả: commit 996c2c9d8425d4be7953c2c0257de0217a2edac7.
- Thông số của nhóm: seed=42, sigma=0.2, các run [50, 100] epochs.
- Đánh giá trên checkpoint cuối run; không sử dụng test để lựa chọn siêu tham số.

## 2. Accuracy và các chỉ số chất lượng (Bảng 2 của paper)
- Accuracy Strategy 15 trong paper: **98.22%**.
- Kết quả do nhóm đo trên Kaggle:

| Run | Accuracy | Micro-F1 | Macro-F1 | Weighted-F1 | Balanced Accuracy | Chênh lệch so với paper |
|---|---:|---:|---:|---:|---:|---:|
| E50 | 95.93% | 0.9593 | 0.6962 | 0.9510 | 0.7083 | -2.29 điểm % |
| E100 | 97.30% | 0.9730 | 0.8049 | 0.9709 | 0.8128 | -0.92 điểm % |

**Nhận xét:** Run E100 đạt Accuracy **97.30%** và Macro-F1 **0.8049**. Cần phân tích những nhãn có F1 thấp và ảnh hưởng của mất cân bằng dữ liệu.

## 3. Thời gian thực nghiệm và CARP (Bảng 3 của paper)
- Tổng runtime LLMEmbed tác giả công bố trên A100: **00:15:54**.
- Tổng runtime CARP tác giả công bố trên A100: **40:08:47**.
- CARP **không được chạy trên Kaggle**; đây là đối chiếu số liệu tài liệu, không phải speedup đo trên cùng hai T4.

| Giai đoạn đo trên Kaggle | Thời gian (giây) | Nguồn đo |
|---|---:|---|
| train_eval_e50 | 36.52 | wrapper timer |
| train_eval_e100 | 69.40 | wrapper timer |

## 4. Phân tích bổ sung ngoài Accuracy
- **Macro-F1 / Weighted-F1 / Micro-F1 / Balanced Accuracy:** đo hiệu quả trên dữ liệu mất cân bằng.
- **Precision, Recall, F1 và số mẫu theo lớp:** xác định những lớp hiếm và khó.
- **Ma trận nhầm lẫn:** tìm các cặp nhãn dễ bị dự đoán sai.
- **Đường cong training loss, Accuracy và Macro-F1:** đây là số liệu train từng epoch, không phải test từng epoch.
- **Thời gian/throughput từng giai đoạn:** chỉ tổng hợp các phép đo có metadata.

## 5. Điện năng và chi phí (Bảng 4–5 của paper)
- Điện năng paper ước lượng trên R8: CARP 7,44 kWh và LLMEmbed 0,06 kWh.
- Chi phí paper nêu cho R8: CARP khoảng 71,74 USD (API lịch sử), LLMEmbed khoảng 0,0039 USD (chi phí điện).
- Các giá trị trong paper không phải điện năng/chi phí thực tế được đo tại Kaggle.
- Phương pháp hạch toán chi phí API và điện không giống nhau; không diễn giải thành so sánh chi phí toàn diện.

## 6. Giới hạn và tính tái lập
- Dữ liệu công khai có thể không hoàn toàn trùng dữ liệu/preprocessing của tác giả.
- GPU, phiên bản thư viện và quy trình tải model trên Kaggle khác môi trường paper.
- Sigma và seed là thiết lập của nhóm, không khẳng định giống tác giả.
- Chỉ kết luận từ các run đã đo; chưa có độ lệch chuẩn từ nhiều seeds.
- Source giữ Softmax trước CrossEntropyLoss nên cần thận trọng khi so sánh giá trị loss.
- Không chọn hyperparameters dựa trên tập test.

## 7. Các bảng và biểu đồ đề xuất cho slide
1. Bảng Accuracy paper/Kaggle E50/E100 và Macro-F1.
2. Biểu đồ train loss, train Accuracy, train Macro-F1 theo epoch.
3. Confusion matrix, bảng per-class F1 và các nhãn thường nhầm.
4. Phân bố số mẫu theo nhãn train/test.
5. Bảng runtime theo giai đoạn; CARP trình bày riêng như đối chứng tài liệu.

## 8. Nguồn tham khảo
- Paper LLMEmbed (ACL 2024): https://aclanthology.org/2024.acl-long.433/
- Git commit: 996c2c9d8425d4be7953c2c0257de0217a2edac7.
- Số liệu Kaggle từ checkpoint, log, dữ liệu nguồn và metadata thực tế.
