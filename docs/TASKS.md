# Giao việc

| Thành viên | Task |
|---|---|
| **Vũ Thường Tín** (trưởng nhóm) | Điều phối nhóm; tạo thư mục Drive chung; chụp webcam set bằng `demo/app.py` (có form đồng ý); tải JAFFE nếu được; chạy demo với model tốt nhất; quay video demo dự phòng; duyệt report; trình bày mở đầu + demo |
| **Lê Xuân Nhật Khôi** | Chạy notebook Kaggle `WORKER = 0` và `WORKER = 2` (phần 0 có CLIP + Grad-CAM); upload zip kết quả lên Drive; kiểm tra hình Grad-CAM (RQ4); phân tích lỗi (~30 ảnh đoán sai); viết ghi chú kết quả RQ1, RQ2, RQ4; trình bày RQ1, RQ2, RQ4 |
| **Nguyễn Vũ** | Chạy notebook Kaggle `WORKER = 1` và `WORKER = 3`; gom 4 zip vào `runs/`, chạy `scripts/analyze.py`, chạy bù run thiếu; chạy RQ5 trên webcam set (+ JAFFE); viết ghi chú kết quả RQ3, RQ5; chốt và commit `report/tables`; trình bày RQ3, RQ5 |
| **Đoàn Phương Khang** | **Train lại theo quy trình công bằng:** chạy `notebooks/kaggle_fair.ipynb` 3 lần với `SESSION = "A"`, `"B"`, `"C"` (Save & Run All, chạy song song nếu được), upload 3 file `runs_fair_*.zip` lên Drive; đưa report lên Overleaf; kiểm chứng 22 tài liệu tham khảo; hoàn thiện Intro, Related Work, Method; viết Results, Discussion, Conclusion, Abstract từ ghi chú của Khôi và Vũ; làm slides (`report/slides.md`); trình bày phương pháp + kết luận |

## Quy trình train công bằng (thay cho grid đầu)

Grid đầu dùng công thức riêng cho từng model (số epoch, learning rate, batch size, dropout, kích thước ảnh khác nhau), nên so sánh RQ1 chưa công bằng. Grid đó giờ chỉ là **pilot**. Quy trình mới (`configs/fair/`, `scripts/run_fair.py`):

- Mọi model dùng chung: 30 epoch tối đa, batch 64, AdamW, weight decay 0.05, warmup + cosine, label smoothing 0.1, dropout 0.1, cùng augmentation, early stopping patience 8 trên val. ResNet-18 và ConvNeXt-T cùng 128px.
- Chỉ learning rate được chọn riêng cho từng model, từ **cùng một lưới** `[3e-5, 1e-4, 3e-4, 1e-3]`, theo **accuracy trên val** (seed 0). Sau đó train thêm seed 1, 2 với learning rate đã chọn, nên mọi model đều có 3 seed. Test không bao giờ dùng để chọn.
- RQ2 (1/5/10/25%) của CNN và ResNet-18 chạy lại theo cùng công thức, với learning rate đã chọn trên toàn bộ dữ liệu.
- CLIP giữ nguyên kết quả cũ (linear probe đã chọn C trên val).

Gom kết quả (Vũ): giải nén cả 3 zip vào cùng thư mục gốc (tạo ra `runs_fair/`), rồi chạy
`python scripts/run_fair.py --assemble runs_paper --main-runs runs` và `python scripts/analyze.py --runs runs_paper`.

Mọi số trong report và slides lấy từ `report/tables/` hoặc `results/tables/` do `analyze.py` sinh ra, không chép tay.
