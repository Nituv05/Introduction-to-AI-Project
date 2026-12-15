# FERPlus · Kết quả huấn luyện theo quy trình chung

Bốn mô hình dùng [cùng quy trình huấn luyện](../../configs/fair/base.yaml) trên 25.060 ảnh train, 3.199 ảnh validation và 3.153 ảnh test. Với mỗi mô hình, nhóm chọn learning rate theo accuracy trên tập validation ở seed 0, rồi chạy thêm seed 1 và 2. Bảng dưới ghi trung bình ± độ lệch chuẩn của ba seed trên tập test, tính theo %.

| Mô hình | Learning rate | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| CNN huấn luyện từ đầu | 0,0003 | 86,17 ± 0,40 | 70,75 ± 1,29 |
| ResNet-18 | 0,001 | 87,44 ± 0,30 | 74,63 ± 0,81 |
| ConvNeXt-T | 0,001 | 87,93 ± 0,76 | 75,75 ± 0,95 |
| ViT-S/16 | 0,0001 | 88,84 ± 0,47 | 76,61 ± 0,61 |

ViT-S/16 đạt accuracy trung bình cao nhất. Chênh lệch với ConvNeXt-T là 0,91 điểm phần trăm. [Kiểm định McNemar](tables/rq1_significance_summary.csv) cho kết quả p < 0,05 ở 4 trong 9 cặp seed của hai mô hình.

## Dữ liệu cho báo cáo

- [Danh sách 48 lượt train](tables/runs.csv) gồm 16 lượt thử learning rate, 8 lượt bổ sung seed và 24 lượt trên các tập con. Cột `in_final=1` đánh dấu 36 lượt dùng cho phân tích. Bốn kết quả seed 0 được sao chép từ `sweep/` sang `final/` và chỉ tính một lần.
- [RQ1](tables/rq1.csv) so sánh bốn mô hình trên toàn bộ dữ liệu. [RQ2](tables/rq2.csv) so sánh CNN và ResNet-18 khi dùng 1%, 5%, 10%, 25% và 100% dữ liệu.
- RQ3 đo [tương quan giữa các cặp nhầm lẫn](tables/rq3_similarity.csv) và [accuracy theo mức đồng thuận của người gán nhãn](tables/rq3_agreement.csv). [Biểu đồ](figures/) có cả bản PNG và PDF.

Các bảng này chỉ dùng kết quả của bốn mô hình vừa huấn luyện. Nhóm ghép thêm CLIP và chạy RQ4, RQ5 theo [phân công](../../docs/TASKS.md).

## Dùng gói kết quả của nhóm

Giải nén `runs_fair.zip` (704 MiB) vào thư mục gốc của repo. Gói chứa 12 checkpoint `best.pt` trên toàn bộ dữ liệu, dự đoán validation và test, chỉ số đánh giá, cấu hình, lịch sử huấn luyện, kết quả chọn learning rate và log của ba phiên. Hai lần khởi động CUDA lỗi ở đầu `logs/fair_A.log` xảy ra trước khi hoàn tất 48 lượt.

Để demo, dùng ViT-S/16 seed 2. Checkpoint này có accuracy validation cao nhất trong 12 checkpoint (89,50%).

```bash
python demo/app.py --checkpoints runs_fair/final/vit_small_frac1_seed2/best.pt
```

Để tạo lại bảng RQ1–RQ3 và biểu đồ từ `final/`, chuẩn bị dữ liệu FERPlus theo [README](../../README.md) rồi chạy lệnh sau. Lệnh ghi ra thư mục riêng để giữ nguyên bảng của báo cáo chung.

```bash
python scripts/analyze.py --runs runs_fair/final --out runs_fair/analysis --tex runs_fair/analysis/tex
```

Mã nguồn lúc train là [`0b6781e`](https://github.com/Nituv05/Introduction-to-AI-Project/commit/0b6781e292ea8913e1701d8416ad00a85d098fda). Môi trường chạy dùng PyTorch 2.15.0+cu132, khởi tạo CUDA trước khi đặt giới hạn 10 GiB và chọn `cuda:0` trong phạm vi GPU được cấp.

SHA-256 của `runs_fair.zip` là `504893285ed2c3b46b21576beb111b29ef9e6b4c2c53f39145c7df3f31c73d37`.
