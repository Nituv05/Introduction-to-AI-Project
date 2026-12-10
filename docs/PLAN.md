# Kế hoạch và phân vai

Đề tài: **From Scratch to Foundation Models: A Systematic Study of Facial Emotion Recognition**.
**Giao việc cụ thể từng người theo thứ tự các bước: xem [`docs/TASKS.md`](TASKS.md).**
Chi tiết câu hỏi nghiên cứu xem `README.md`. Các lệnh chạy cụ thể nằm trong README và `notebooks/kaggle_train.ipynb`.

## Việc cần làm ngay
- [ ] Gửi đơn xin **RAF-DB** (email cho tác giả, cần email trường). Đồng thời tải **JAFFE** làm phương án dự phòng.
- [ ] Mỗi người tạo tài khoản Kaggle, xác minh số điện thoại để bật GPU và Internet cho notebook.
- [x] Repo đã ở https://github.com/Nituv05/Introduction-to-AI-Project (notebook đã trỏ tới repo này).
- [ ] Chạy thử `python -m pytest -v` trên máy mỗi người.

## Các giai đoạn (làm chồng lấn, không chờ nhau)
| Giai đoạn | Việc | Xong khi |
|---|---|---|
| 1. Khởi động | Cài môi trường, xin RAF-DB, mở notebook Kaggle; Khang đưa report lên Overleaf và kiểm chứng trích dẫn | 4 người chạy được pytest, Kaggle đang chạy |
| 2. Thí nghiệm | Khôi chạy phần 0, 2; Vũ chạy phần 1, 3; trưởng nhóm chụp webcam set, chuẩn bị JAFFE/RAF-DB | Đủ 4 zip trên Drive |
| 3. Tổng hợp | Vũ chạy `analyze.py` + RQ5; Khôi phân tích Grad-CAM và lỗi; ghi chú kết quả cho Khang; **chốt kết quả** | Đủ bảng/hình RQ1–RQ5 |
| 4. Hoàn thiện | Khang viết Results/Discussion + slides; trưởng nhóm quay video demo, tổ chức tập thuyết trình | Report 8–9 trang, slides, video |

## Phân vai (4 người)
Xem chi tiết trong [`docs/TASKS.md`](TASKS.md):
- **Trưởng nhóm**: điều phối, RAF-DB/JAFFE, webcam set, demo + video dự phòng.
- **Lê Xuân Nhật Khôi**: chạy Kaggle phần 0 và 2, CLIP, Grad-CAM; ghi chú kết quả RQ1, RQ2, RQ4.
- **Nguyễn Vũ**: chạy Kaggle phần 1 và 3, gom kết quả, `analyze.py`; ghi chú kết quả RQ3, RQ5.
- **Đoàn Phương Khang**: report + slides.

## Gom kết quả
Khôi và Vũ tải `runs_worker<i>.zip` từ tab Output của Kaggle lên Drive; Vũ giải nén cả 4 file vào cùng `runs/` và `results/rq4/`. Sau đó chạy `python scripts/analyze.py`. Report LaTeX sẽ tự lấy `report/tables/*.tex` và `results/figures/*.pdf`.

## Rủi ro
- RAF-DB không kịp: dùng JAFFE + webcam set.
- Hết GPU Kaggle: bỏ seed 2 của ViT/ConvNeXt trước, giữ đủ 3 seed cho CNN/ResNet.
- MediaPipe không cài được: chạy `fer.explain --regions grid` (đã có sẵn).
- Demo trực tiếp lỗi (camera, ánh sáng): dùng `--video` với video quay sẵn.
