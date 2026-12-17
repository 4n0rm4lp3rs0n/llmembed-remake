# Bản vá các Bug trong Repo tác giả `ChunLiu-cs/LLMEmbed-ACL2024`

Đối chiếu trực tiếp commit `996c2c9d8425d4be7953c2c0257de0217a2edac7` với bài báo *LLMEmbed (ACL 2024)* và bản tái hiện `LLMEmbed/reproduction/llmembed_reproduce_r52.ipynb`:

| # | File gốc trong repo tác giả | Bug trong repo gốc | Ảnh hưởng thực tế | Cách sửa đã áp dụng |
|---|---|---|---|---|
| 1 | `DownstreamModel.py` (L24, L54) + `main.py` (L45) | `forward()` áp `nn.Softmax(dim=1)` rồi truyền vào `nn.CrossEntropyLoss()` (**Double Softmax**) | Loss bị chặn dưới $\ln(C-1+e)-1$, gradient nhân $p_c(1-p_c) \to 0$ làm **chết 46/52 lớp R52** (`Macro-F1 = 0.0847`) và lớp hiếm R8 (`F1 = 0`) | Trả raw logits (`DownstreamModel_fixed.py`, hoặc `model.softmax = nn.Identity()` trong notebook fixed) |
| 2 | `llama2_embedding/rep_extract.py` (L19, L51, L59) | Gán `pad_token = "[PAD]"` (`id=0 = <unk>`) + `padding="max_length"` + unmasked `.mean(dim=1)` | ~88–89% vị trí trung bình trên R8/R52 (`1024`) và SST-2 (`128`) là `<unk>` padding | Dùng `pad_token = eos_token`, `padding=True` (dynamic) và attention-masked mean pooling ở FP32 trước khi cast FP16 |
| 3 | `model_op.py` & `model_op_multi.py` | Tính `acc`/`macro_f1` theo từng batch rồi lấy `np.mean(...)`; `Test` chia `avg_loss` theo số batch `(batch_i+1)` thay vì số mẫu | Batch cuối nhỏ (vd. 141/2189 mẫu R8 test) bị gắn trọng số bằng batch 1024; Macro-F1 train từng batch thiếu lớp hiếm | Tích lũy theo tổng số mẫu toàn epoch trong wrapper của `llmembed-trainer-fixed.ipynb` |
| 4 | `DownstreamModel.py` (L59) | `DownstreamModel(2)` thiếu đối số `SIGMA` | `TypeError` khi chạy trực tiếp file | Sửa thành `DownstreamModel(class_num=2, SIGMA=0.2)` |
| 5 | *Paper gốc Eq. 3 (tr. 5)* | In nhầm $\frac{1-e^{-\sigma X}}{1+e^{-\sigma X}} = \tanh(2\sigma X)$ | Đúng toán học là $\tanh(\sigma X / 2) = 2\,\text{sigmoid}(\sigma X)-1$ | Code `2*torch.sigmoid(SIGMA*X)-1` đã đúng với vế phân thức |
