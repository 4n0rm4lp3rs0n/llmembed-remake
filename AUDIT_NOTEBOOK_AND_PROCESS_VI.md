# Báo cáo Kiểm toán & Sửa Lỗi — 3 Notebook (`trainer`, `show`, `agnews-mr`) vs Paper ACL 2024 & `LLMEmbed/`

**Phạm vi kiểm toán:** Tập trung trực tiếp vào 3 notebook thực nghiệm của người dùng (`llmembed-trainer.ipynb`, `llmembed-show.ipynb`, `llmembed-agnews-mr.ipynb`) cùng toàn bộ kết quả/log sinh ra từ chúng (`R8`, `R52`, `SST-2`), đối chiếu chặt chẽ với:
- **Bài báo gốc:** `LLMEmbed/LLMEmbed - Rethinking Lightweight LLM’s Genuine Function.pdf` (Chun Liu et al., ACL 2024, tr. 7994–8004, Tables 1–5).
- **Repo chính thức của tác giả:** `LLMEmbed/LLMEmbed-ACL2024/` (`ChunLiu-cs/LLMEmbed-ACL2024`, commit `996c2c9d8425d4be7953c2c0257de0217a2edac7`).
- **Bản tái hiện đối chứng trong `LLMEmbed/`:** `LLMEmbed/reproduction/llmembed_reproduce_r52.ipynb`, `LLMEmbed/results/` và `LLMEmbed/README.md`.

---

## Tóm tắt Nhanh

1. **Tính chính xác của kết quả 3 dataset (`R8`, `R52`, `SST-2`):** Mọi con số giữa `predictions.csv`, `per_class.csv`, `confusion.csv`, `tong_hop_R8_R52_SST2.csv`, `dataset/*/test.json` và training log **khớp tuyệt đối (sai số < 1e-12)**.
2. **Trạng thái `llmembed-agnews-mr.ipynb`:** Notebook có `17` cell nhưng **chưa chạy cell nào (`0` cell thực thi)** nên **chưa có kết quả chạy Kaggle cho AGNews/MR**. Đã tạo bản sửa lỗi đầy đủ [`notebooks/llmembed-agnews-mr-fixed.ipynb`](notebooks/llmembed-agnews-mr-fixed.ipynb) sẵn sàng chạy khi cần.
3. **Các lỗi nghiêm trọng bắt nguồn từ chính repo tác giả (`ChunLiu-cs/LLMEmbed-ACL2024`) đã được xác nhận và vá sạch:**
   - **Bug tác giả #1 (NGHIÊM TRỌNG NHẤT):** `DownstreamModel.py` gọi `nn.Softmax(dim=1)` trước `nn.CrossEntropyLoss()` (**Double Softmax**) → làm chết `46/52` lớp R52 (`Macro-F1 = 0.0847`) và `1/8` lớp R8 (`F1 = 0`).
   - **Bug tác giả #2 (NGHIÊM TRỌNG):** `llama2_embedding/rep_extract.py` đặt `pad_token = "[PAD]"` (`id = 0 = <unk>`) + `padding="max_length"` + unmasked `.mean(dim=1)` → ~88–89% vị trí bị pha loãng bởi `<unk>`.
   - **Bug tác giả #3:** `model_op.py` & `model_op_multi.py` lấy trung bình đều không trọng số theo từng batch cho `loss`/`acc`/`macro_f1`.
   - **Bug tác giả #4:** `DownstreamModel.py` dòng 59 (`DownstreamModel(2)`) thiếu tham số `SIGMA`.
   - **Lỗi in ấn trong Paper gốc (Eq. 3, tr. 5):** Paper in $rac{1-e^{-\sigma X}}{1+e^{-\sigma X}} = 	anh(2\sigma X)$ (đúng toán học là $	anh(\sigma X / 2) = 2\,	ext{sigmoid}(\sigma X) - 1$; code tác giả `2*F.sigmoid(SIGMA*X)-1` đúng theo vế phân thức).
4. **Cả 3 notebook đã được tạo phiên bản sửa lỗi (`notebooks/*-fixed.ipynb`) kèm bản vá độc lập (`author_repo_patch/DownstreamModel_fixed.py`)** và kiểm tra tĩnh thành công (AST + kiểm tra biến chưa định nghĩa xuyên cell).

---

## Phần I. Đối chiếu Paper ACL 2024 & Bug trong Repo Tác giả (`LLMEmbed-ACL2024`)

### 1. [BUG TÁC GIẢ #1 — NGHIÊM TRỌNG NHẤT] Double Softmax (`Softmax → CrossEntropyLoss`)

- **Vị trí trong repo tác giả:** `LLMEmbed/LLMEmbed-ACL2024/DownstreamModel.py` (dòng 24, 54) kết hợp `main.py` (dòng 45).
- **Cơ chế lỗi:** `DownstreamModel.forward()` trả về `self.softmax(output)` (xác suất $p \in [0,1]^C$), sau đó `main.py` đưa trực tiếp vào `nn.CrossEntropyLoss()` (vốn áp dụng `LogSoftmax` lần thứ hai).
- **Chứng minh bằng công thức & log chạy thật:**
  - Loss tối thiểu lý thuyết khi mô hình dự đoán hoàn hảo ($p_y = 1$) bị kẹt tại cận dưới:
    $$\mathcal{L}_{\min}(C) = \ln(C - 1 + e) - 1$$
  - Đối chiếu số liệu log Kaggle thực tế:
    - **R8 ($C=8$):** $\mathcal{L}_{\min} = 1.2740$ → log E100 đạt train loss `1.2907`, test loss `1.3010`.
    - **SST-2 ($C=2$):** $\mathcal{L}_{\min} = 0.3133$ → log E100 đạt train loss `0.3324`, test loss `0.3696`.
    - **R52 ($C=52$):** $\mathcal{L}_{\min} = 2.9873$ (ngẫu nhiên $= \ln 52 = 3.9512$) → log E100 mới xuống `3.1757`, test loss `3.1493`.
  - Gradient qua lớp `Softmax` đầu bị nhân thêm $p_c(1 - p_c)$. Với R52 ($C=52$), lúc khởi tạo $p_c pprox 1/52$, gradient giảm **~52×** ngay từ bước đầu; với `batch_size=1024` (chỉ 7 bước cập nhật/epoch trên 6,532 mẫu), 2 lớp lớn nhất (`earn` 43.5%, `acq` 24.4%) nhanh chóng đẩy các lớp thiểu số về $p_c 	o 0 \Rightarrow p_c(1-p_c) 	o 0$ (**triệt tiêu gradient hoàn toàn**).
  - Hệ quả thực tế: R52 E50 chỉ nhận diện được `4/52` lớp (`48/52` lớp F1=0), R52 E100 chỉ nhận diện `6/52` lớp (`46/52` lớp F1=0, `Macro-F1 = 0.0847`, kém paper `−13.90 pp`). Trên R8, lớp ít mẫu nhất (`class 3`, 41 train / 10 test) cũng chết hẳn `F1 = 0.0000`.
- **Đối chứng ngay trong `LLMEmbed/reproduction/llmembed_reproduce_r52.ipynb`:** Khi chuyển sang `controlled` (bỏ Softmax trả raw logits, dùng masked mean pooling + AdamW), cùng kiến trúc LLMEmbed đạt **R52: `93.22%` Acc / `0.4985` Macro-F1** (tăng `+11.44 pp` Acc và **~6× Macro-F1**) và **R8: `0.9151` Macro-F1**.
- **Cách sửa đã áp dụng:**
  - Trong `author_repo_patch/DownstreamModel_fixed.py`: bỏ `self.softmax` khỏi `forward()` (chỉ bật nếu truyền `return_probs=True`).
  - Trong `llmembed-trainer-fixed.ipynb` và `llmembed-agnews-mr-fixed.ipynb`: bật cờ `FIX_AUTHOR_DOUBLE_SOFTMAX = True` đặt `model.softmax = nn.Identity()` trước khi train — vừa sửa triệt để Double Softmax, vừa giữ nguyên `state_dict` 100% tương thích với `llmembed-show-fixed.ipynb` (có thể tắt về `False` nếu muốn tái hiện hành vi lỗi gốc).

### 2. [BUG TÁC GIẢ #2 — NGHIÊM TRỌNG] LLaMA-2 Extraction dùng `<unk>` (`pad_token_id=0`) & Unmasked Mean Pooling

- **Vị trí trong repo tác giả:** `LLMEmbed/LLMEmbed-ACL2024/llama2_embedding/rep_extract.py` (dòng 19, 51, 59).
- **Cơ chế lỗi:**
  - Gán `tokenizer.pad_token = "[PAD]"` — vì vocab LLaMA-2 không có token `"[PAD]"`, tokenizer ánh xạ nó sang `unk_token_id = 0`.
  - Ép `padding="max_length"` lên `1024` (R8/R52) hoặc `128` (SST-2), sau đó lấy `.mean(dim=1)` **không nhân `attention_mask`**.
  - Với độ dài trung bình thực tế R8 ~85 từ, R52 ~91 từ, SST-2 ~9.4 từ, có tới **~88–89% vị trí trong phép trung bình là token padding `<unk>`**, pha loãng nghiêm trọng biểu diễn ngữ nghĩa của các văn bản ngắn và lớp thiểu số.
- **Sai khác backbone giữa Paper và Code tác giả:** Paper Table 2 ghi `LLaMA2-7B` (`Llama-2-7b-hf`), trong khi `rep_extract.py` của tác giả nạp `llama2-7b-chat-hf`.
- **Cách sửa đã áp dụng:** Cờ `FIX_LLAMA_MASKED_MEAN = True` trong `llmembed-trainer-fixed.ipynb` và `llmembed-agnews-mr-fixed.ipynb` dùng `pad_token = eos_token`, dynamic padding (`padding=True`), và attention-masked mean pooling trên FP32 trước khi cast FP16.

### 3. [BUG TÁC GIẢ #3] Trung bình theo Batch không Trọng số trong `model_op.py` & `model_op_multi.py`

- **Vị trí:** `LLMEmbed/LLMEmbed-ACL2024/model_op.py` & `model_op_multi.py`.
- **Cơ chế lỗi:** `Train()` tính `acc`/`macro_f1` trên từng batch rồi `np.mean(...)`, còn `Test()` chia `avg_loss / (batch_i + 1)` theo số batch thay vì tổng số mẫu. Trên R8 test (`2,189` mẫu, `batch_size=1024`), batch cuối chỉ có `141` mẫu nhưng bị gắn trọng số bằng `33.3%` (ngang batch `1,024` mẫu); trên R52, `macro_f1` theo từng batch bỏ sót các lớp hiếm.
- **Cách sửa đã áp dụng:** Wrapper `train_strategy15_seeded.py` trong `llmembed-trainer-fixed.ipynb` tích lũy `loss_sum` theo số mẫu và tính `accuracy` / `micro_f1` / `macro_f1` / `F1 Score` trên toàn bộ epoch và toàn tập test.

### 4. Sai khác Dữ liệu & Giao thức Thực nghiệm so với Paper Section 4.1

| Dataset | Paper (Section 4.1) | Dữ liệu chạy trên Kaggle | Nhận xét |
| :--- | :--- | :--- | :--- |
| **R8** | 5,485 / 2,189, 8 lớp, max words = **964** | 5,485 / 2,189 (Hendrycks), max words = **764** | Đã tiền xử lý mạnh hơn (lowercase, bỏ số/dấu câu), không còn tên chủ đề gốc (`0..7`). |
| **R52** | 6,532 / 2,568, 52 lớp, max words = **1039** | 6,532 / 2,568 (Hendrycks), max words = **841** | Văn bản ngắn hơn bản Reuters gốc ~200 từ tối đa. |
| **SST-2** | 67,349 / 872, 2 lớp, max words = 56 | 67,349 / 872 (`nyu-mll/glue` `validation`) | Khớp split với `rep_extract.py` của tác giả; do không có validation split để early-stop, E100 bị overfit nhẹ so với E50 (`94.61%` → `94.15%`). |
| **MR** | 40,000 / 10,000, max words = 2470, paper `max_len=3000/1500` | `llmembed-agnews-mr` cắt `llama_max_len=1024`, tự re-split IMDb 50k seed 42 | Cần ghi chú rõ không phải split gốc tác giả và có truncation ở 1024 token. |

---

## Phần II. Chi tiết Bug theo từng Notebook & Các Sửa đổi Đã Áp dụng

### 1. `llmembed-trainer.ipynb` → Bản sửa: [`notebooks/llmembed-trainer-fixed.ipynb`](notebooks/llmembed-trainer-fixed.ipynb)

| # | Vị trí gốc | Vấn đề phát hiện | Cách sửa trong `llmembed-trainer-fixed.ipynb` |
|---|---|---|---|
| 1 | Cell 18 (wrapper gọi `DownstreamModel` + `model_op*`) | Kế thừa nguyên Double Softmax & batch-averaging của repo tác giả | Thêm `--fix-double-softmax` (`model.softmax = nn.Identity()`) và tính metric sample-weighted toàn epoch/test; giữ nguyên `state_dict`. |
| 2 | Cell 12 & 16 (`extract_chunked`, `run_llama2`) | Gán `pad_token="[PAD]"` (`id=0=<unk>`) + `padding="max_length"` + unmasked `.mean(dim=1)` | Thêm cờ `FIX_LLAMA_MASKED_MEAN = True` dùng `eos_token`, dynamic padding và attention-masked FP32 mean pooling. |
| 3 | Cell 21 (`backup_training_results`) | Nén toàn bộ `RUNS.rglob("*")` không lọc `DATASET` → gây đóng gói nhầm **922 MB R8 vào backup R52** (`1.53 GB`) và cả 3 dataset vào backup SST-2 (`2.05 GB`) | Lọc nghiêm ngặt theo tiền tố `f"{DATASET}_"` + `train_strategy15_seeded.py` + dataset JSON + timing JSON đúng của `DATASET`. |
| 4 | Cell 14 & 16 | Cấu hình extraction quá chậm: BERT/RoBERTa ép `max_length=512, padding="max_length", batch_size=8` (làm SST-2 tốn 5h38m!); LLaMA-2 ép `batch_size=1, chunk_size=16` | Tăng mặc định BERT/RoBERTa `batch_size=32, chunk_size=256`, LLaMA-2 `batch_size=8` (≤256 tok) / `2` (>256 tok), `chunk_size=64` kèm dynamic padding & tự động giảm `batch_size` nếu CUDA OOM. |
| 5 | Cell 16 (`AutoModelForCausalLM.from_pretrained`) | Truyền `dtype=torch.float16` chỉ chạy trên `transformers >= 5.x` (lỗi trên `4.x`) | Tự chọn `dtype` (v5+) hoặc `torch_dtype` (v4.x) theo `transformers.__version__`. |
| 6 | Cell 10, 12, 18 | Default arg `dataset=DATASET` bind sớm; thiếu `cuda.synchronize()` trước `t0`; `old_y` không ép `.long()`; chưa bật `cudnn.deterministic=True`; không có tùy chọn validation split | Đổi default arg sang `None`, thêm `sync_gpus()` trước và sau đo, ép `.long()`, bật `cudnn.deterministic=True`, và bổ sung tùy chọn `VAL_RATIO` để chọn `best_epoch`. |

### 2. `llmembed-show.ipynb` → Bản sửa: [`notebooks/llmembed-show-fixed.ipynb`](notebooks/llmembed-show-fixed.ipynb)

| # | Vị trí gốc | Vấn đề phát hiện | Cách sửa trong `llmembed-show-fixed.ipynb` |
|---|---|---|---|
| 1 | Cell 22 & 27 (Section K & M) | Section M ghi đè `r8_metrics.*`, `r8_repro_manifest.json`, `r8_e*_training_history.csv` do Section E/F/I tạo, làm **mất** `balanced_accuracy`, `macro_precision`, `macro_recall`, `eval_wall_seconds`, `micro_f1`, `versions`, `hardware` | Tính đầy đủ tất cả chỉ số đó cho **cả 3 dataset** ngay ở Section K; giữ nguyên `versions`, `hardware`, `micro_f1` ở Section M; tương thích cả checkpoint đã sửa Double Softmax. |
| 2 | Cell 12 (`parse_history`) | Chỉ parse `macro_f1`, bỏ sót `F1 Score:` của SST-2 (`model_op.py` nhị phân) khiến biểu đồ thứ 3 bị trống nếu chạy `DATASET="sst2"` | Bổ sung regex `F1 Score:` và tự động vẽ cột `f1_score_log` khi `DATASET == "sst2"`. |
| 3 | Cell 24 (Section L2) | Luôn xuất cặp `*_f1_tat_ca` và `*_f1_15_lop_f1_thap` cho mọi dataset dù SST-2 chỉ có 2 lớp và R8 chỉ có 8 lớp (tạo hình trùng lặp gây rối) | Chỉ xuất `*_f1_15_lop_f1_thap` khi số lớp có mẫu test `> 15` (tức R52). |
| 4 | Cell 10, 20, 27 | Cell 10 thiếu `labels=labels` trong `f1_score` và thiếu `cuda.synchronize()` trước `start`; chỉ R8 có `accuracy_comparison.*` và số liệu Table 4–5 paper | Đồng bộ đầy đủ `labels=labels`, `cuda.synchronize()`, biểu đồ `<ds>_accuracy_comparison.{png,svg,pdf}` và bảng tham chiếu Table 4–5 cho cả 3 dataset. |

### 3. `llmembed-agnews-mr.ipynb` → Bản sửa: [`notebooks/llmembed-agnews-mr-fixed.ipynb`](notebooks/llmembed-agnews-mr-fixed.ipynb)

| # | Vị trí gốc | Vấn đề phát hiện | Cách sửa trong `llmembed-agnews-mr-fixed.ipynb` |
|---|---|---|---|
| 1 | Cell 0 vs Cell 2 | Cell 0 ghi *"Mặc định cờ nặng False"* nhưng Cell 2 đang đặt toàn bộ `DO_PREPARE_DATA` … `DO_BACKUP = True` | Đặt toàn bộ cờ nặng về `False` đúng như mô tả để tránh chạy nhầm khi bấm Run All. |
| 2 | Cell 8, 10, 12 | Kế thừa nguyên 2 bug repo tác giả: Double Softmax (`Softmax → CrossEntropyLoss`) và LLaMA-2 `<unk>` unmasked padding | Thêm cờ `FIX_AUTHOR_DOUBLE_SOFTMAX = True` và `FIX_LLAMA_MASKED_MEAN = True`. |
| 3 | Cell 8 & 10 | AGNews có `120,000` mẫu train nhưng dùng `batch_size=1, chunk_size=16` (LLaMA-2) và `batch_size=8, max_length=512, padding="max_length"` (BERT/RoBERTa) → ước tính ~14–15 giờ, **vượt giới hạn 12 giờ/session của Kaggle** | Dùng dynamic padding + `batch_size=32, chunk_size=256` (BERT/RoBERTa) + `batch_size=8` (AGNews) / `2` (MR), `chunk_size=128` có tự động giảm batch khi OOM. |
| 4 | Cell 10 (`dtype=torch.float16`) | Không tương thích `transformers 4.x` | Tự động chọn `dtype` vs `torch_dtype` theo phiên bản `transformers`. |
| 5 | Cell 12 (`torch.load(..., weights_only=True)`) | `record` lưu trực tiếp đầu ra `accuracy_score`/`f1_score` (có thể là `np.float64` trên sklearn mới) vào `checkpoint_latest.pt` → có nguy cơ crash `UnpicklingError` khi resume với `weights_only=True` trên PyTorch 2.6+ | Ép tường minh toàn bộ giá trị số trong `record` & metadata sang kiểu Python thuần `int`/`float`. |
| 6 | Cell 14 (`evaluate`) | `f1_score(..., average="weighted")` thiếu `zero_division=0` và thiếu `balanced_accuracy`, `zero_f1_classes` | Bổ sung đầy đủ `labels=labels, zero_division=0`, `balanced_accuracy`, `zero_f1_classes` và hỗ trợ tùy chọn `VAL_RATIO`. |

---

## Phần III. Ghi nhận Kiểm toán Tính Toàn vẹn Log & Dữ liệu

1. **R8 có 2 phiên huấn luyện:** Backup gốc (`36.52s / 69.40s`, dùng để đánh giá trong `llmembed-show.ipynb`) và phiên chạy lại trong `log-trainer/r8/llmembed-trainer.log` (`35.77s / 66.22s`); hai phiên có cùng test accuracy tới 4 chữ số thập phân (`0.9593` và `0.9730`).
2. **SST-2 phiên log mới skip train:** `log-trainer/sst2/llmembed-trainer.log` bỏ qua bước train vì đã khôi phục checkpoint cũ từ backup; do đó `runtime_comparison.csv` lấy thời gian classifier từ `run_metadata.json` backup (`210.70s` / `414.56s`) và thời gian extraction từ log mới (`20,280.44s` train / `263.65s` test).
3. **Khử trùng lặp khi đóng gói GitHub:**
   - Loại bỏ `~922 MB` bản sao R8 bị đóng gói nhầm trong `LLMEmbed_R52_TRAIN_CP_backup`.
   - Loại bỏ 4 file `tải xuống.txt` trùng từng byte với log gốc.
   - Loại bỏ toàn bộ 7 file `.pt` (~2.04 GiB) khỏi thư mục commit (lưu SHA256 và đường dẫn backup gốc trong `summary/checkpoints_manifest.json`) để đảm bảo **mọi file trong thư mục đều < 5 MB** (dưới rất xa ngưỡng 100 MB của GitHub).
