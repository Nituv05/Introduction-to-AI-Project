# Giao việc từng thành viên (nhóm 4 người, hạn nộp Thứ Ba 15/12)

Chỉ còn 4 ngày, nên phạm vi đã được **cắt gọn**:
- Chạy grid ở chế độ `--quick` (notebook bật sẵn): 32 lần train, ước tính khoảng 7 giờ GPU, mỗi phần 1,5–2,2 giờ. CNN và ResNet-18 vẫn chạy 3 seed; ConvNeXt-T và ViT-S chạy 1 seed.
- **Bỏ RAF-DB** (không kịp chờ duyệt). RQ5 dùng **webcam set của nhóm**, cộng thêm JAFFE nếu tải được ngay.
- Report giữ đủ 5 câu hỏi nghiên cứu (RQ1–RQ5) và demo.

| Thành viên | Vai | Phần Kaggle (`WORKER`) |
|---|---|---|
| **Vũ Thường Tín** (trưởng nhóm) | Điều phối, webcam set, demo + video dự phòng, duyệt report | – |
| **Lê Xuân Nhật Khôi** | Chạy Kaggle, CLIP, Grad-CAM, phân tích lỗi (RQ1, RQ2, RQ4) | **0** và **2** |
| **Nguyễn Vũ** | Chạy Kaggle, gom kết quả, `analyze.py`, RQ5 (RQ3, RQ5) | **1** và **3** |
| **Đoàn Phương Khang** | Report + slides | – |

**Luồng công việc:**
```
Khôi + Vũ chạy Kaggle → zip lên Drive → Vũ gom vào runs/ → analyze.py → bảng + hình
Khôi + Vũ viết ghi chú kết quả (gạch đầu dòng có số) → Khang viết thành văn trong report và slides
Tín: webcam set → Vũ chạy RQ5; Tín chạy demo bằng model tốt nhất
```

---

## Thứ Sáu 11/12 – Hôm nay: khởi động mọi thứ
**Mục tiêu cuối ngày: cả 4 phần Kaggle đã chạy, webcam set đã chụp xong.**

| Ai | Việc |
|---|---|
| Mọi người | Clone `https://github.com/Nituv05/Introduction-to-AI-Project`, cài theo README, chạy `python -m pytest -v` (phải thấy **38 passed**) |
| **Tín** | Tạo thư mục **Drive chung**. Thử tải JAFFE; nếu phải chờ duyệt thì bỏ |
| **Tín** | Viết form đồng ý; tập trung cả nhóm chụp **webcam set** bằng `python demo/app.py --checkpoints <best.pt bất kỳ>` (phím `c`, rồi `0–7` để lưu đúng nhãn): mỗi người 7 biểu cảm × 10 ảnh, 2 điều kiện sáng → `webcam_set/` khoảng 280 ảnh. Đưa lên Drive (không public) |
| **Khôi** | Tạo tài khoản Kaggle (xác minh số điện thoại để bật GPU + Internet). Mở `notebooks/kaggle_train.ipynb`, thêm dataset `deadskull7/fer2013`, đặt `WORKER = 0`, **Run All**. Xong thì mở **phiên mới** với `WORKER = 2` |
| **Vũ** | Như Khôi, với `WORKER = 1` rồi phiên mới `WORKER = 3` |
| **Khang** | Đưa `report/` lên **Overleaf** (có sẵn template IEEE), chia sẻ cho nhóm. Bắt đầu **kiểm chứng 22 tài liệu tham khảo** trong `refs.bib` trên Google Scholar |

Nếu Kaggle cho chạy 2 phiên GPU cùng lúc thì chạy song song cả 2 phần; nếu không, chạy phần thứ hai ngay khi phần đầu xong (kể cả qua đêm). Mỗi phần xong thì tải `runs_worker<i>.zip` từ tab Output lên Drive.

## Thứ Bảy 12/12 – Có kết quả
**Mục tiêu cuối ngày: đủ bảng/hình RQ1–RQ5 và ghi chú kết quả cho Khang.**

| Ai | Việc |
|---|---|
| **Vũ** | Tải 4 zip về, giải nén vào `runs/` và `results/rq4/`, chạy `python scripts/analyze.py` → đủ **32 runs + CLIP**. Thiếu run nào thì chạy bù `python scripts/run_grid.py --quick --worker <i> --n-workers 4`. Gửi `results/` + `report/tables/` lên Drive |
| **Vũ** | RQ5: chạy `fer.evaluate` và `fer.clip_eval --external webcam=webcam_set` (thêm `jaffe=...` nếu có), chạy lại `analyze.py`. Viết **ghi chú kết quả RQ3, RQ5** (5–7 gạch đầu dòng có số) |
| **Khôi** | Kiểm tra `results/figures/rq4_*.pdf`; viết **ghi chú kết quả RQ1, RQ2, RQ4**. **Phân tích lỗi**: xem khoảng 30 ảnh test model tốt nhất đoán sai, phân loại nguyên nhân (nhãn mơ hồ, che mặt, nghiêng đầu, ...) |
| **Tín** | Lấy `best.pt` của `vgg_cnn_frac1_seed0` và model tốt nhất từ Vũ; chạy demo, đo fps, thử đổi model (`m`) và Grad-CAM (`g`) |
| **Khang** | Xong kiểm chứng trích dẫn; hoàn thiện Intro, Related Work, Method |

## Chủ Nhật 13/12 – Viết report
**Mục tiêu cuối ngày: report đủ 8–9 trang, không còn `[TODO]`. Chốt kết quả, không chạy thêm thí nghiệm.**

| Ai | Việc |
|---|---|
| **Khang** | Viết Results RQ1–RQ5 từ ghi chú của Khôi và Vũ, Discussion (dùng phân tích lỗi của Khôi), Conclusion, Abstract (điền số chính) |
| **Khôi, Vũ** | Đọc phần Results của mình, sửa ngay mọi chỗ sai số liệu; trả lời câu hỏi của Khang |
| **Vũ** | **Chốt**: chạy `analyze.py` lần cuối, commit `report/tables/*.tex` và `results/tables/*.csv` |
| **Tín** | **Quay video demo dự phòng** (~1 phút: đổi model, bật Grad-CAM, đủ biểu cảm). Bắt đầu duyệt report |

## Thứ Hai 14/12 – Slides và tập thuyết trình
| Ai | Việc |
|---|---|
| **Khang** | Hoàn thiện `report/slides.md` (12 slide; xuất PDF/PPTX bằng Marp), chèn hình từ `results/figures/` |
| **Tín** | Duyệt report lần cuối (mọi số khớp `report/tables`), compile PDF |
| Mọi người | **Tập thuyết trình ít nhất 1 lần**, bấm giờ. Chia phần: Tín mở đầu + demo; Khôi RQ1, RQ2, RQ4; Vũ RQ3, RQ5; Khang phương pháp + kết luận |

## Thứ Ba 15/12 – Nộp và thuyết trình
Nộp report PDF + link repo. Mang theo video demo dự phòng.

---

## Nếu bị trễ
| Tình huống | Cách xử lý |
|---|---|
| Một phần Kaggle chưa xong vào sáng 12/12 | Người còn lại chạy hộ phần đó (script tự bỏ qua các run đã xong) |
| Vẫn thiếu run vào tối 12/12 | Chạy `analyze.py` với các run đã có; bảng ghi đúng số seed thực tế |
| Không có JAFFE | RQ5 chỉ dùng webcam set |
| Khang không kịp viết Results | Khôi và Vũ viết thẳng đoạn văn cho phần của mình vào Overleaf |
| Thiếu thời gian nữa | Bỏ RQ2 khỏi slides (vẫn giữ trong report). **Không cắt** RQ1, RQ3, RQ4 và demo |

## Code cần hiểu (để trả lời câu hỏi của thầy)
- **Tín:** `demo/app.py`, `src/fer/face.py`, `src/fer/data/transforms.py`
- **Khôi:** `src/fer/train.py`, `configs/base.yaml`, `src/fer/models/factory.py`, `src/fer/clip_eval.py`, `src/fer/explain.py`
- **Vũ:** `scripts/run_grid.py`, `src/fer/results.py`, `scripts/analyze.py`, `src/fer/metrics.py`, `src/fer/evaluate.py`
- **Khang:** `README.md`, `report/main.tex`, `report/refs.bib`, `configs/base.yaml`

## Quy tắc chung
- Mọi số trong report/slides phải lấy từ `report/tables/*.tex` hoặc `results/tables/*.csv` do `analyze.py` sinh ra. **Không chép số tay, không ước lượng.**
- Không commit dữ liệu, ảnh mặt, checkpoint, token (đã chặn trong `.gitignore`; vẫn xem `git status` trước khi commit).
