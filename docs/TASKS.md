# Giao việc từng thành viên (nhóm 4 người)

Thời gian gấp, nên làm **song song ngay từ đầu** và theo đúng thứ tự các bước bên dưới. Không chờ nhau trừ chỗ ghi rõ "cần … trước".

| Thành viên | Vai | Phần Kaggle (`WORKER`) | Sản phẩm chính |
|---|---|---|---|
| _(tên trưởng nhóm)_ | Trưởng nhóm: điều phối, dữ liệu ngoài, demo | – | RAF-DB/JAFFE, webcam set, demo + video dự phòng |
| **Lê Xuân Nhật Khôi** | Chạy model trên Kaggle (phần 1) + CLIP + Grad-CAM | **0** và **2** | Kết quả RQ1, RQ2, RQ4 + ghi chú kết quả |
| **Nguyễn Vũ** | Chạy model trên Kaggle (phần 2) + tổng hợp kết quả | **1** và **3** | `runs/` đầy đủ, bảng/hình từ `analyze.py`, RQ3, RQ5 |
| **Đoàn Phương Khang** | Report + slides | – | `report/main.tex` (8–9 trang), slides |

**Cách chia Kaggle:** grid gồm 36 lần train, chia thành 4 phần (`N_WORKERS = 4`). Mỗi phần ước tính khoảng 2,5 giờ GPU T4, chạy trong **một phiên notebook riêng** (Kaggle giới hạn 12 giờ một phiên và không giữ file giữa các phiên). Khôi chạy phần 0 và 2, Vũ chạy phần 1 và 3. Phần 0 chạy thêm CLIP. Có thể mở 2 phiên song song nếu tài khoản cho phép, để xong nhanh hơn.

**Luồng công việc:**
```
Khôi + Vũ chạy Kaggle → zip lên Drive → Vũ gom vào runs/ → analyze.py → bảng + hình
Khôi + Vũ viết "ghi chú kết quả" (gạch đầu dòng có số) → Khang viết thành văn trong report và slides
Trưởng nhóm: dữ liệu ngoài + webcam set → Vũ chạy RQ5; demo; duyệt report
```

---

## Bước 0 – Mọi người, làm ngay
- [ ] Clone repo `https://github.com/Nituv05/Introduction-to-AI-Project`, cài môi trường theo README, chạy `python -m pytest -v`, phải thấy **38 passed**.
- [ ] Đọc `README.md` (5 câu hỏi nghiên cứu).
- [ ] Vào thư mục **Drive chung** của nhóm (trưởng nhóm tạo): nơi để file zip kết quả, ghi chú, video demo. Không đẩy dữ liệu/checkpoint lên GitHub.

---

## Trưởng nhóm
**Hiểu code:** `demo/app.py`, `src/fer/face.py`, `src/fer/data/transforms.py`, `scripts/prepare_external.py`.

1. [ ] **Gửi email xin RAF-DB ngay** bằng email trường. Đồng thời tải JAFFE làm dự phòng. Tạo thư mục Drive chung.
2. [ ] Kiểm tra Khôi và Vũ đã bắt đầu chạy Kaggle.
3. [ ] Viết form đồng ý; chụp **webcam set** bằng `demo/app.py` (phím `c`, rồi `0–7` để lưu đúng nhãn): mỗi người 7 biểu cảm × 10 ảnh, 2 điều kiện sáng → `webcam_set/<emotion>/` ≥ 250 ảnh. Gửi Vũ qua Drive (không public).
4. [ ] Chuẩn bị dữ liệu ngoài: có RAF-DB thì `prepare_external.py rafdb`, chưa có thì dùng ngay `prepare_external.py jaffe` (không chờ RAF-DB). Gửi thư mục cho Vũ.
5. [ ] *Cần `best.pt` từ Vũ trước:* chạy demo với `vgg_cnn_frac1_seed0` và model tốt nhất, đo fps, thử ở phòng thuyết trình.
6. [ ] **Quay video demo dự phòng** (~1 phút: đổi model bằng `m`, bật Grad-CAM bằng `g`, đủ biểu cảm).
7. [ ] Đọc duyệt toàn bộ report, kiểm tra mọi số khớp với `report/tables`.
8. [ ] Tổ chức tập thuyết trình ít nhất 1 lần, bấm giờ; trình bày phần demo.

## Lê Xuân Nhật Khôi – Kaggle phần 0 và 2, CLIP, Grad-CAM (RQ1, RQ2, RQ4)
**Hiểu code:** `src/fer/train.py`, `configs/base.yaml`, `src/fer/models/factory.py`, `src/fer/clip_eval.py`, `src/fer/explain.py` (Grad-CAM, *heat density*).

1. [ ] Tạo tài khoản Kaggle, xác minh số điện thoại. Mở `notebooks/kaggle_train.ipynb`, bật GPU + Internet, thêm dataset `deadskull7/fer2013`.
2. [ ] Chạy **phần 0**: đặt `WORKER = 0`, Run All (có CLIP + Grad-CAM). Tải `runs_worker0.zip` lên Drive.
3. [ ] Chạy **phần 2** trong phiên mới: `WORKER = 2`. Tải `runs_worker2.zip` lên Drive.
4. [ ] *Cần bảng/hình từ Vũ trước:* viết **ghi chú kết quả RQ1, RQ2, RQ4** (5–7 gạch đầu dòng mỗi RQ, có số liệu và tên file nguồn) cho Khang.
5. [ ] **Phân tích lỗi**: xem khoảng 30 ảnh test model tốt nhất đoán sai (từ `predictions_test.npz`), phân loại nguyên nhân (nhãn mơ hồ, che mặt, nghiêng đầu, ...) để Khang dùng cho phần Discussion.
6. [ ] Đọc lại phần RQ1, RQ2, RQ4 Khang đã viết, sửa chỗ sai số liệu.

## Nguyễn Vũ – Kaggle phần 1 và 3, tổng hợp kết quả (RQ3, RQ5)
**Hiểu code:** `scripts/run_grid.py`, `src/fer/results.py`, `scripts/analyze.py`, `src/fer/metrics.py` (McNemar, bootstrap, `human_confusion`), `src/fer/evaluate.py`.

1. [ ] Như Khôi: tài khoản Kaggle, notebook sẵn sàng.
2. [ ] Chạy **phần 1**: `WORKER = 1`, Run All. Tải `runs_worker1.zip` lên Drive.
3. [ ] Chạy **phần 3** trong phiên mới: `WORKER = 3`. Tải `runs_worker3.zip` lên Drive.
4. [ ] Tải 4 zip về máy, giải nén vào `runs/` và `results/rq4/`, chạy `python scripts/analyze.py` → phải thấy đủ **36 runs + CLIP**. Gửi `results/` + `report/tables/` lên Drive cho Khôi và Khang.
5. [ ] Run nào thiếu thì chạy bù: `python scripts/run_grid.py --worker <i> --n-workers 4` (run đã xong sẽ bỏ qua).
6. [ ] *Cần dữ liệu ngoài từ trưởng nhóm trước:* RQ5 – chạy `fer.evaluate` và `fer.clip_eval --external` (lệnh trong README), rồi chạy lại `analyze.py` → có `report/tables/rq5.tex`.
7. [ ] Viết **ghi chú kết quả RQ3, RQ5** (5–7 gạch đầu dòng, có số) cho Khang.
8. [ ] **Chốt kết quả**: chạy `analyze.py` lần cuối, commit `report/tables/*.tex` và `results/tables/*.csv`. Sau bước này không chạy thêm thí nghiệm.

## Đoàn Phương Khang – Report + slides
**Hiểu code (mức đọc):** `README.md`, `report/main.tex`, `report/refs.bib`, `report/slides.md`, `configs/base.yaml` (để mô tả đúng protocol).

Report đã build được (khoảng 5 trang) với Intro, Related Work, Method, Limitations/Ethics và bảng dữ liệu. Việc của Khang là **hoàn thiện, kiểm chứng và viết phần kết quả**, không viết lại từ đầu. Các bước 1–3 làm ngay, không cần chờ kết quả.

1. [ ] Đưa `report/` lên **Overleaf** (có sẵn template IEEE), chia sẻ cho nhóm, compile được PDF.
2. [ ] **Kiểm chứng 22 tài liệu tham khảo** trong `refs.bib` (tên, tác giả, năm, hội nghị) trên Google Scholar; đọc lướt 6–8 bài chính.
3. [ ] Hoàn thiện Intro, Related Work, Method; điền tên trưởng nhóm, trường, học kỳ.
4. [ ] *Cần ghi chú của Khôi và Vũ trước:* viết Results RQ1–RQ5 (thay các `[TODO]`), chèn bảng/hình do `analyze.py` sinh.
5. [ ] Viết Discussion (dùng phân tích lỗi của Khôi), Conclusion, Abstract (điền số chính).
6. [ ] Hoàn thiện `report/slides.md` (12 slide; xuất PDF/PPTX bằng Marp), chèn hình từ `results/figures/`.
7. [ ] Kiểm tra lần cuối: mọi số khớp `report/tables/*.tex`, report 8–9 trang, nộp PDF.

**Chia phần thuyết trình** (khoảng 10–12 phút): trưởng nhóm mở đầu + demo; Khôi RQ1, RQ2, RQ4; Vũ RQ3, RQ5; Khang phương pháp + kết luận.

---

## Điểm nghẽn cần theo dõi (trưởng nhóm)
| Điểm nghẽn | Ai chờ | Nếu chậm |
|---|---|---|
| 4 file zip Kaggle | Vũ, rồi cả nhóm | Người còn lại chạy hộ phần bị thiếu (resume tự động) |
| Bảng/hình từ `analyze.py` | Khôi, Khang | Vũ gửi bản chạy với các run đã có, cập nhật sau |
| Dữ liệu ngoài + webcam set | Vũ (RQ5) | Bỏ RAF-DB, dùng JAFFE + webcam |
| Ghi chú kết quả | Khang | Khôi, Vũ viết thẳng đoạn văn cho phần của mình |

**Nếu thiếu thời gian, cắt theo thứ tự này** (vẫn đủ câu chuyện nghiên cứu): (1) bỏ seed 2 của ViT và ConvNeXt; (2) bỏ RAF-DB; (3) RQ2 chỉ giữ ResNet-18 + CLIP probe. **Không cắt** RQ1, RQ3, RQ4 và demo.

## Quy tắc chung
- Mọi số trong report/slides phải lấy từ `report/tables/*.tex` hoặc `results/tables/*.csv` do `analyze.py` sinh ra. **Không chép số tay, không ước lượng.**
- Không commit dữ liệu, ảnh mặt, checkpoint, token (đã chặn trong `.gitignore`; vẫn xem `git status` trước khi commit).
- Mỗi người làm trên nhánh riêng (`git switch -c <ten>`) rồi mở Pull Request; trưởng nhóm review và merge.
