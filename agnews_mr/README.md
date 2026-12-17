# AGNews & MR — Trạng thái Thực nghiệm (`llmembed-agnews-mr.ipynb`)

- **Trạng thái hiện tại:** **CHƯA CHẠY TRÊN KAGGLE** (`notebooks/original_unexecuted/llmembed-agnews-mr.ipynb` có `0/17` cell đã thực thi; không có file checkpoint, log hay metrics nào được sinh ra từ notebook này).
- **Không điền số liệu giả:** Thư mục này cố ý không sao chép số liệu của nhánh khác (ví dụ kết quả `controlled` trong `LLMEmbed/results/`) để giữ ranh giới nguồn bằng chứng minh bạch tuyệt đối.
- **Notebook đã sửa lỗi sẵn sàng chạy trên Kaggle:** [`../notebooks/llmembed-agnews-mr-fixed.ipynb`](../notebooks/llmembed-agnews-mr-fixed.ipynb).

## Các lỗi quan trọng đã sửa trong `llmembed-agnews-mr-fixed.ipynb` trước khi chạy
1. **Sửa lỗi Double Softmax của repo tác giả (`FIX_AUTHOR_DOUBLE_SOFTMAX = True`):** Thay `model.softmax = nn.Identity()` trước `nn.CrossEntropyLoss()`.
2. **Sửa lỗi LLaMA-2 `<unk>` unmasked padding (`FIX_LLAMA_MASKED_MEAN = True`):** Dùng `pad_token = eos_token`, dynamic padding (`padding=True`) và attention-masked mean pooling ở FP32 trước khi cast FP16.
3. **Sửa nguy cơ quá giới hạn 12 giờ Kaggle trên AGNews (120k mẫu):** Chuyển từ `batch_size=1` (LLaMA-2) và `batch_size=8, max_length=512, padding="max_length"` (BERT/RoBERTa) sang dynamic padding + `batch_size=32` (BERT/RoBERTa) + `batch_size=8` (AGNews) / `2` (MR) có tự động hạ batch khi OOM.
4. **Sửa tương thích `transformers 4.x / 5.x` (`dtype` vs `torch_dtype`), sửa `weights_only=True` ép `float(...)` tránh lỗi `np.float64` khi resume checkpoint, bật mặc định `DO_* = False` đúng như mô tả, và thêm `zero_division=0` + `balanced_accuracy` ở bước đánh giá.**
5. **Tùy chọn `VAL_RATIO` (mặc định `0.0`, có thể đặt `0.1`):** Hỗ trợ tách validation phân tầng để chọn `best_epoch` tránh overfitting.
