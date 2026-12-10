# Kế hoạch và phân vai

Đề tài: **From Scratch to Foundation Models: A Systematic Study of Facial Emotion Recognition**.
**Giao việc cụ thể từng người theo thứ tự các bước: xem [`docs/TASKS.md`](TASKS.md).**
Chi tiết câu hỏi nghiên cứu xem `README.md`. Các lệnh chạy cụ thể nằm trong README và `notebooks/kaggle_train.ipynb`.

## Phạm vi (hạn nộp 15/12)
- Grid chế độ `--quick`: 32 lần train (CNN và ResNet-18 3 seed; ConvNeXt-T và ViT-S 1 seed), khoảng 7 giờ GPU chia 4 phần.
- Bỏ RAF-DB; RQ5 dùng webcam set của nhóm (+ JAFFE nếu có).
- Lịch từng ngày 11/12 → 15/12: xem [`docs/TASKS.md`](TASKS.md).

## Phân vai (4 người)
Xem chi tiết trong [`docs/TASKS.md`](TASKS.md):
- **Vũ Thường Tín** (trưởng nhóm): điều phối, webcam set, demo + video dự phòng, duyệt report.
- **Lê Xuân Nhật Khôi**: chạy Kaggle phần 0 và 2, CLIP, Grad-CAM; ghi chú kết quả RQ1, RQ2, RQ4.
- **Nguyễn Vũ**: chạy Kaggle phần 1 và 3, gom kết quả, `analyze.py`; ghi chú kết quả RQ3, RQ5.
- **Đoàn Phương Khang**: report + slides.

## Gom kết quả
Khôi và Vũ tải `runs_worker<i>.zip` từ tab Output của Kaggle lên Drive; Vũ giải nén cả 4 file vào cùng `runs/` và `results/rq4/`. Sau đó chạy `python scripts/analyze.py`. Report LaTeX sẽ tự lấy `report/tables/*.tex` và `results/figures/*.pdf`.

## Rủi ro
- Thiếu run vào tối 12/12: chạy `analyze.py` với các run đã có, bảng ghi đúng số seed thực tế.
- MediaPipe không cài được: chạy `fer.explain --regions grid` (đã có sẵn).
- Demo trực tiếp lỗi (camera, ánh sáng): dùng `--video` với video quay sẵn.
