# Kế hoạch 3 tuần và phân vai

Đề tài: **From Scratch to Foundation Models: A Systematic Study of Facial Emotion Recognition**.
**Giao việc cụ thể từng người, hạn chót và mốc kiểm tra: xem [`docs/TASKS.md`](TASKS.md).**
Chi tiết câu hỏi nghiên cứu xem `README.md`. Các lệnh chạy cụ thể nằm trong README và `notebooks/kaggle_train.ipynb`.

## Việc cần làm NGAY ngày 1
- [ ] Gửi đơn xin **RAF-DB** (email cho tác giả, cần email trường). Đồng thời tải **JAFFE** làm phương án dự phòng.
- [ ] Mỗi người tạo tài khoản Kaggle, xác minh số điện thoại để bật GPU và Internet cho notebook.
- [x] Repo đã ở https://github.com/Nituv05/Introduction-to-AI-Project (notebook đã trỏ tới repo này).
- [ ] Chạy thử `python -m pytest -v` trên máy mỗi người.

## Timeline
| Ngày | Việc | Kết quả kiểm tra |
|---|---|---|
| 1–2 | Đọc related work (danh sách trong `report/refs.bib`), tải data, xin RAF-DB | Mỗi người viết tóm tắt 3–4 bài |
| 3–5 | Chạy baseline `vgg_cnn` + `resnet18` seed 0, CLIP zero-shot; thử demo webcam với model đầu tiên | ResNet-18 đạt khoảng ≥ 80% trên FERPlus test |
| 6–7 | Chia grid: mỗi người chạy `WORKER = i` trên Kaggle | Có kết quả RQ1 cho 2–3 model |
| 8–12 | Chạy hết grid RQ1/RQ2, CLIP probes, chụp webcam set (demo, phím `c`), RQ5, Grad-CAM (RQ4) | `scripts/analyze.py` sinh đủ bảng/hình |
| 13–14 | Viết Intro, Related Work, Method trong `report/main.tex` | Bản nháp 4 trang |
| 15–16 | Chạy bù, test thống kê. **Freeze thí nghiệm hết ngày 16** | Mọi bảng/hình là bản cuối |
| 17–19 | Viết Results + Discussion, đọc chéo | Report 8–9 trang |
| 20–21 | Slides (`report/slides.md`), quay video demo dự phòng, tập thuyết trình 2 lần | Slides + video |

## Phân vai (5 người; nếu 4 người thì gộp vai 3 và 4)
1. **Data**: tải và kiểm tra data, `prepare_external.py`, tổ chức chụp webcam set (có consent), RQ5.
2. **Training**: điều phối grid trên Kaggle, gom `runs/` từ mọi người, theo dõi run lỗi.
3. **Foundation & evaluation**: CLIP (`clip_eval.py`), test thống kê, RQ3 (model vs người).
4. **Interpretability**: Grad-CAM (`explain.py`), RQ4, phân tích lỗi (xem ảnh bị đoán sai).
5. **Demo & presentation**: `demo/app.py`, video dự phòng, slides.

Ai cũng viết phần report tương ứng với vai của mình. Họp sync 15 phút mỗi 2 ngày.

## Gom kết quả
Mỗi người tải `runs_worker<i>.zip` từ tab Output của Kaggle và giải nén vào cùng một thư mục `runs/` và `results/rq4/` trên máy người phụ trách vai 2. Sau đó chạy `python scripts/analyze.py`. Report LaTeX sẽ tự lấy `report/tables/*.tex` và `results/figures/*.pdf`.

## Rủi ro
- RAF-DB không kịp: dùng JAFFE + webcam set.
- Hết GPU Kaggle: bỏ seed 2 của ViT/ConvNeXt trước, giữ đủ 3 seed cho CNN/ResNet.
- MediaPipe không cài được: chạy `fer.explain --regions grid` (đã có sẵn).
- Demo trực tiếp lỗi (camera, ánh sáng): dùng `--video` với video quay sẵn.
