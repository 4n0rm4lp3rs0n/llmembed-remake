# Kết quả Thực nghiệm & Mã nguồn Đã Sửa Lỗi — LLMEmbed Strategy 15

Thư mục này tổng hợp gọn, sạch, **sẵn sàng push lên GitHub** toàn bộ kết quả chạy thực nghiệm trên Kaggle từ **đúng 3 notebook** (`llmembed-trainer.ipynb`, `llmembed-show.ipynb`, `llmembed-agnews-mr.ipynb`), kèm theo **phiên bản đã sửa lỗi của cả 3 notebook**, **bản vá repo tác giả (`author_repo_patch/`)**, và **báo cáo kiểm toán chi tiết đối chiếu với Paper ACL 2024 & `LLMEmbed/`**.

> **Sẵn sàng cho GitHub (giới hạn 100 MB/file):** 7 file `model_checkpoint.pt` (~292 MiB/file, tổng ~2.04 GiB) đã được loại khỏi gói commit và chặn bằng [`.gitignore`](.gitignore). Toàn bộ metadata (`run_metadata.json`) và mã băm SHA256/vị trí lưu cục bộ của 7 checkpoint được ghi đầy đủ trong [`summary/checkpoints_manifest.json`](summary/checkpoints_manifest.json).
> **Xem báo cáo kiểm toán & danh sách lỗi đã sửa:** [`AUDIT_NOTEBOOK_AND_PROCESS_VI.md`](AUDIT_NOTEBOOK_AND_PROCESS_VI.md).

---

## 1. Cấu trúc Thư mục

| Đường dẫn | Nội dung |
| :--- | :--- |
| [`notebooks/`](notebooks/) | Gồm 3 bản đã sửa lỗi (`llmembed-trainer-fixed.ipynb`, `llmembed-show-fixed.ipynb`, `llmembed-agnews-mr-fixed.ipynb`), 2 bản gốc đã chạy trên Kaggle (`executed_kaggle/llmembed-{trainer,show}.ipynb` còn nguyên output/biểu đồ làm bằng chứng), và 1 bản gốc chưa chạy (`original_unexecuted/llmembed-agnews-mr.ipynb`). |
| [`author_repo_patch/`](author_repo_patch/) | [`DownstreamModel_fixed.py`](author_repo_patch/DownstreamModel_fixed.py) và [`README_PATCH.md`](author_repo_patch/README_PATCH.md) tổng hợp các bug trong repo gốc `ChunLiu-cs/LLMEmbed-ACL2024` (commit `996c2c9`). |
| [`summary/`](summary/) | [`master_3datasets_summary.csv`](summary/master_3datasets_summary.csv) & [`.json`](summary/master_3datasets_summary.json), [`tong_hop_R8_R52_SST2.csv`](summary/tong_hop_R8_R52_SST2.csv), [`paper_reference_table2_table3.csv`](summary/paper_reference_table2_table3.csv), [`bao_cao_tong_hop_R8_R52_SST2_vi.md`](summary/bao_cao_tong_hop_R8_R52_SST2_vi.md), bảng thời gian 18 công đoạn từ log trainer (`runtime_comparison.csv`, `backbone_extraction.csv`, `runtime_audit_manifest.json`), [`checkpoints_manifest.json`](summary/checkpoints_manifest.json) và [`consolidation_manifest.json`](summary/consolidation_manifest.json). |
| [`r8/`](r8/), [`r52/`](r52/), [`sst2/`](sst2/) | Dữ liệu (`dataset/`), metadata checkpoint (`checkpoints/*/run_metadata.json`), log huấn luyện & script wrapper (`logs/`), metrics/predictions/per-class/confusion/history từ `llmembed-show` (`metrics/`), và biểu đồ PNG/SVG/PDF (`figures/`). *(Đã loại bỏ 922 MB bản sao R8 bị đóng gói nhầm trong backup R52.)* |
| [`agnews_mr/`](agnews_mr/) | Trạng thái rõ ràng: **chưa chạy trên Kaggle** (0 cell thực thi trong `llmembed-agnews-mr.ipynb`); hướng dẫn dùng bản đã sửa `notebooks/llmembed-agnews-mr-fixed.ipynb`. |
| [`figures/`](figures/) | 3 bộ biểu đồ liên dataset xuất trực tiếp từ `llmembed-show.ipynb` (`do_lech_accuracy_3_dataset.*`, `kaggle_train_eval_runtime.*`, `paper_carp_llmembed_runtime.*`). |
| [`logs/`](logs/) | Log đầy đủ phiên Kaggle Show (`show_3datasets/llmembed-show.log`) và 3 phiên Trainer (`trainer_sessions/{r8,r52,sst2}_llmembed-trainer.log`), đã loại bỏ các file `tải xuống.txt` trùng lặp. |

---

## 2. Kết quả Thực nghiệm Đã Xác minh (`llmembed-trainer` + `llmembed-show`)

### 2.1. Chất lượng phân loại — Đối chiếu Paper ACL 2024 (Table 2, Strategy 15)

Các lượt chạy lịch sử trên Kaggle (`Tesla T4`, commit `996c2c9`, `seed=42`, `sigma=0.2`, `batch_size=1024`, `lr=1e-4`, bám sát repo tác giả **trước khi vá lỗi Double Softmax & `<unk>` unmasked padding**):

| Dataset | Train / Test | Lớp | Epoch | Paper Acc | Kaggle Acc | Δ Acc (pp) | Macro-F1 | Weighted-F1 | Balanced Acc | Lớp F1=0 | Train Loss | Test Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R8** | 5,485 / 2,189 | 8 | 50 | 98.22% | 95.93% | −2.29 | 0.6962 | 0.9510 | 0.7083 | 1 / 8 | 1.3186 | 1.3190 |
| **R8** | 5,485 / 2,189 | 8 | 100 | 98.22% | **97.30%** | **−0.92** | **0.8049** | **0.9709** | **0.8128** | 1 / 8 | 1.2907 | 1.3010 |
| **R52** | 6,532 / 2,568 | 52 | 50 | 95.68% | 74.30% | −21.38 | 0.0504 | 0.6824 | 0.0744 | 48 / 52 | 3.2520 | 3.2301 |
| **R52** | 6,532 / 2,568 | 52 | 100 | 95.68% | **81.78%** | **−13.90** | **0.0847** | **0.7620** | **0.1083** | 46 / 52 | 3.1757 | 3.1493 |
| **SST-2** | 67,349 / 872\* | 2 | 50 | 95.76% | **94.61%** | **−1.15** | **0.9461** | **0.9461** | **0.9463** | 0 / 2 | 0.3372 | 0.3674 |
| **SST-2** | 67,349 / 872\* | 2 | 100 | 95.76% | 94.15% | −1.61 | 0.9415 | 0.9415 | 0.9416 | 0 / 2 | 0.3324 | 0.3696 |
| **AGNews** | 120,000 / 7,600 | 4 | — | 95.83% | *Chưa chạy* | — | — | — | — | — | — | — |
| **MR** | 40,000 / 10,000 | 2 | — | 95.49% | *Chưa chạy* | — | — | — | — | — | — | — |

*\*SST-2 đánh giá trên 872 mẫu GLUE `validation` (khớp `rep_extract.py` của repo tác giả). Binary F1 lớp 1 của SST-2 là `0.9464` (E50) và `0.9421` (E100). Mọi số liệu 3 dataset đều khớp tuyệt đối (< 1e-12) khi tính lại trực tiếp từ `predictions.csv`.*

### 2.2. Thời gian thực nghiệm (Kaggle 2×T4 vs Paper Table 3 A100-40G)

| Dataset | Train Extract (Kaggle) | Test Extract (Kaggle) | Train+Eval E50 (Kaggle) | Tổng đo E50 (Kaggle) | Train+Eval E100 (Kaggle) | Tổng đo E100 (Kaggle) | Paper LLMEmbed E50 (A100) | Paper CARP (A100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SST-2** | 05:38:00 (20,280.44s) | 00:04:24 (263.65s) | 00:03:31 (210.70s\*) | 05:45:55 | 00:06:55 (414.56s\*) | 05:49:19 | 00:22:11 | 79:31:09 |
| **R8** | 01:37:28 (5,847.87s) | 00:39:03 (2,343.39s) | 00:00:36 (35.77s / 36.52s\*\*) | 02:17:07 | 00:01:06 (66.22s / 69.40s\*\*) | 02:17:37 | 00:15:54 | 40:08:47 |
| **R52** | 01:55:34 (6,933.71s) | 00:45:26 (2,726.17s) | 00:00:38 (37.96s) | 02:41:38 | 00:01:10 (69.60s) | 02:42:09 | 00:18:45 | 44:56:23 |

*\*SST-2 phiên log mới `log-trainer/sst2` bỏ qua (SKIP) bước train do đã khôi phục checkpoint cũ; runtime lấy từ `run_metadata.json` backup.*  
*\*\*R8 có 2 phiên train: backup gốc (`36.52s / 69.40s`) và phiên chạy lại (`35.77s / 66.22s`); Accuracy/F1 test trùng nhau tới 4 chữ số thập phân.*

---

## 3. Tóm tắt Bug Repo Tác giả & Bug Notebook Đã Sửa

Chi tiết đầy đủ nằm tại [`AUDIT_NOTEBOOK_AND_PROCESS_VI.md`](AUDIT_NOTEBOOK_AND_PROCESS_VI.md) và [`author_repo_patch/README_PATCH.md`](author_repo_patch/README_PATCH.md):

1. **Bug repo tác giả #1 — Double Softmax (`DownstreamModel.py` + `main.py`):** Áp `nn.Softmax(dim=1)` trước `nn.CrossEntropyLoss()`, làm loss kẹt ở cận dưới $\ln(C-1+e)-1$ và triệt tiêu gradient $p_c(1-p_c) 	o 0$ khiến R52 chết `46/52` lớp (`Macro-F1 = 0.0847`). **Đã sửa** bằng `FIX_AUTHOR_DOUBLE_SOFTMAX = True` (`model.softmax = nn.Identity()`) trong `llmembed-trainer-fixed.ipynb`, `llmembed-agnews-mr-fixed.ipynb` và `author_repo_patch/DownstreamModel_fixed.py`.
2. **Bug repo tác giả #2 — LLaMA-2 `<unk>` Unmasked Padding (`llama2_embedding/rep_extract.py`):** Gán `pad_token = "[PAD]"` (`id = 0 = <unk>`) + `padding="max_length"` + unmasked `.mean(dim=1)` khiến ~88–89% vector bị pha loãng bởi `<unk>`. **Đã sửa** bằng `FIX_LLAMA_MASKED_MEAN = True` (`pad_token = eos_token`, dynamic padding, attention-masked FP32 mean pooling).
3. **Bug repo tác giả #3 — Batch-averaging không trọng số (`model_op.py` & `model_op_multi.py`):** Trung bình đều loss/acc/Macro-F1 theo từng batch thay vì theo số mẫu toàn epoch. **Đã sửa** trong wrapper huấn luyện của `llmembed-trainer-fixed.ipynb`.
4. **Bug `llmembed-trainer.ipynb`:** Backup Cell 21 nén toàn bộ `kaggle_runs/` của dataset khác; `dtype=torch.float16` gãy trên `transformers 4.x`; extraction chậm cực đoan (`batch_size=1` LLaMA-2, `batch_size=8 / max_length=512` FP32 BERT/RoBERTa); thiếu GPU sync trước `t0` và `cudnn.deterministic=True`; thiếu tùy chọn `VAL_RATIO`. **Đã sửa toàn bộ trong `llmembed-trainer-fixed.ipynb`.**
5. **Bug `llmembed-show.ipynb`:** Section M ghi đè mất các cột của Section E/I trên R8 (`balanced_accuracy`, `eval_wall_seconds`, `versions`, `hardware`); Cell 12 không parse `F1 Score:` của SST-2; Cell 24 xuất trùng hình `15_lop_f1_thap` cho SST-2 (2 lớp) và R8 (8 lớp); Cell 10 thiếu `labels=labels` trong `f1_score` và thiếu GPU sync trước đo eval. **Đã sửa toàn bộ trong `llmembed-show-fixed.ipynb`.**
6. **Bug `llmembed-agnews-mr.ipynb`:** Ngoài 2 bug repo tác giả, bản gốc bật sẵn tất cả cờ nặng `DO_* = True`, `batch_size=1` trên AGNews 120k vượt giới hạn 12h Kaggle, `dtype=torch.float16` gãy `transformers 4.x`, `weights_only=True` có nguy cơ lỗi nếu sklearn trả `np.float64` vào `history`, và `f1_score(..., average="weighted")` thiếu `zero_division=0`. **Đã sửa toàn bộ trong `llmembed-agnews-mr-fixed.ipynb`.**
