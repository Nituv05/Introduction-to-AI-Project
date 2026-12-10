# Giao việc từng thành viên

> **Ngày 1 = Thứ Sáu 11/12/2026, hạn cuối Ngày 21 = 31/12/2026.** Nếu hạn nộp của môn khác, dịch toàn bộ ngày theo.
> Điền tên vào bảng dưới. Mỗi người có **một số WORKER cố định** để chạy notebook Kaggle (không trùng nhau).

| Vai | Thành viên | WORKER | Phụ trách RQ | Phần report | Phần slides |
|---|---|---|---|---|---|
| A. Trưởng nhóm, Training | _(tên)_ | 0 | RQ1 | Intro, Experimental Setup, Conclusion | Mở đầu, RQ1 |
| B. Data & Generalisation | _(tên)_ | 1 | RQ5 | Data (Method 3.1), RQ5 | RQ5 |
| C. Foundation model & Thống kê | _(tên)_ | 2 | RQ2, RQ3 | Related Work, RQ2, RQ3 | RQ2, RQ3 |
| D. Interpretability | _(tên)_ | 3 | RQ4 | Method 3.6, RQ4, Discussion | RQ4 |
| E. Demo & Thuyết trình | _(tên)_ | 4 | Demo | Section Demo, Limitations & Ethics | Demo, Limitations, kết luận |

Nhóm 4 người: bỏ vai E. Việc demo chia cho A (chạy demo) và D (Grad-CAM trên demo); dùng `--n-workers 4` (sửa `N_WORKERS = 4` trong notebook).

---

## Việc CHUNG của mọi người (hạn Ngày 3 – 13/12)
- [ ] Clone repo, cài môi trường theo README, chạy `python -m pytest -v`, phải thấy **38 passed**.
- [ ] Tạo tài khoản Kaggle, xác minh số điện thoại (để bật GPU + Internet).
- [ ] Mở `notebooks/kaggle_train.ipynb` trên Kaggle, sửa `WORKER` = số của mình, **Run All**. Phần của mỗi người mất khoảng 2–3 giờ GPU (ước tính), không cần ngồi canh.
- [ ] Khi xong: tải `runs_worker<i>.zip` từ tab Output, upload lên **thư mục Drive chung** của nhóm (không đẩy lên GitHub vì có checkpoint nặng).
- [ ] Đọc hiểu phần code của vai mình (liệt kê bên dưới) để trả lời được câu hỏi của thầy về phần đó.

---

## A. Trưởng nhóm, Training (WORKER 0)
**Hiểu code:** `src/fer/train.py`, `configs/base.yaml`, `scripts/run_grid.py`, `src/fer/models/factory.py`.

| Hạn | Việc | Xong khi |
|---|---|---|
| Ngày 2 (12/12) | Tạo thư mục Drive chung, chia vai, điền bảng trên | Ai cũng biết WORKER của mình |
| Ngày 3 (13/12) | Chạy notebook WORKER 0 (có cả CLIP vì `RUN_CLIP = WORKER == 0`) | Có `runs_worker0.zip` trên Drive |
| Ngày 7 (17/12) | Gom zip của cả nhóm vào `runs/` + `results/rq4/` trên máy mình, chạy `python scripts/analyze.py` | In ra **36 runs + CLIP** (mỗi model đủ 3 seed), không có lỗi |
| Ngày 8 (18/12) | Ai chưa chạy xong thì tự chạy giúp shard đó (lệnh resume được, run đã xong sẽ bỏ qua) | Grid đủ |
| Ngày 14 (24/12) | Viết Intro + Experimental Setup | Có trong `report/main.tex` |
| Ngày 16 (26/12) | **Freeze thí nghiệm**: chạy `analyze.py` lần cuối, commit `report/tables/*.tex` | Không ai chạy thêm thí nghiệm |
| Ngày 19 (29/12) | Đọc soát toàn bộ report, viết Conclusion, compile PDF | Report 8–9 trang |

## B. Data & Generalisation (WORKER 1) – RQ5
**Hiểu code:** `src/fer/data/ferplus.py` (quy tắc majority), `src/fer/data/folder.py`, `scripts/prepare_external.py`, `src/fer/evaluate.py`.

| Hạn | Việc | Xong khi |
|---|---|---|
| **Ngày 1 (11/12)** | **Gửi email xin RAF-DB** (dùng email trường, theo hướng dẫn trên trang RAF-DB). Tải JAFFE (Zenodo) làm dự phòng | Đã gửi email; có JAFFE |
| Ngày 3 (13/12) | Chạy notebook WORKER 1 | Zip trên Drive |
| Ngày 6 (16/12) | Viết form đồng ý cho mỗi người được chụp; tổ chức chụp **webcam set**: mỗi người 7 biểu cảm × 10 ảnh, 2 điều kiện sáng, chụp bằng `demo/app.py` phím `c` rồi `0–7` | `webcam_set/<emotion>/` có ≥ 300 ảnh, có consent |
| Ngày 10 (20/12) | `prepare_external.py` cho RAF-DB (hoặc JAFFE); chạy `fer.evaluate` + `fer.clip_eval --external` cho mọi run `frac1` (lệnh trong README) | Có `external_*.json`, `analyze.py` in ra bảng `rq5.tex` |
| Ngày 14 (24/12) | Viết phần Data + RQ5 trong report | |

**Dự phòng:** RAF-DB chưa trả lời đến Ngày 9 thì dùng JAFFE + webcam set, ghi rõ trong report.

## C. Foundation model & Thống kê (WORKER 2) – RQ2, RQ3
**Hiểu code:** `src/fer/clip_eval.py`, `src/fer/data/subsample.py` (vì sao subset lồng nhau), `src/fer/metrics.py` (McNemar, bootstrap, `human_confusion`).

| Hạn | Việc | Xong khi |
|---|---|---|
| Ngày 2 (12/12) | Đọc 6–8 bài trong `report/refs.bib`, mỗi bài 3 câu tóm tắt | File tóm tắt trên Drive |
| Ngày 3 (13/12) | Chạy notebook WORKER 2 | Zip trên Drive |
| Ngày 10 (20/12) | Từ output `analyze.py`: đọc `rq1_significance.csv`, `rq2.csv`, `rq3_similarity.csv`, `rq3_agreement.csv`; viết 5–7 nhận xét có số liệu | Ghi chú trên Drive |
| Ngày 14 (24/12) | Viết Related Work | |
| Ngày 18 (28/12) | Viết Results RQ2 + RQ3 (thay các `[TODO]`) | |

## D. Interpretability (WORKER 3) – RQ4
**Hiểu code:** `src/fer/explain.py` (Grad-CAM tự viết, cách tính *heat density*), `scripts/analyze.py` phần `rq4`.

| Hạn | Việc | Xong khi |
|---|---|---|
| Ngày 3 (13/12) | Chạy notebook WORKER 3 (notebook tự chạy Grad-CAM cho run `frac1_seed0` của mình) | Zip trên Drive |
| Ngày 9 (19/12) | Kiểm tra `results/rq4/`: đủ 4 model × (`grid` + `landmarks`); thiếu thì chạy `python -m fer.explain --run runs/<model>_frac1_seed0 --regions landmarks` | Có `rq4_region_density.pdf`, `rq4_mean_cams.pdf` |
| Ngày 11 (21/12) | **Phân tích lỗi**: xem 30 ảnh test bị model tốt nhất đoán sai (dùng `predictions_test.npz`), phân loại nguyên nhân (nhãn mơ hồ, che mặt, góc nghiêng, ...) | Bảng phân loại lỗi trên Drive |
| Ngày 18 (28/12) | Viết Results RQ4 + Discussion | |

## E. Demo & Thuyết trình (WORKER 4)
**Hiểu code:** `demo/app.py`, `src/fer/face.py`, `src/fer/data/transforms.py` (vì sao webcam phải qua đúng tiền xử lý như lúc train).

| Hạn | Việc | Xong khi |
|---|---|---|
| Ngày 3 (13/12) | Chạy notebook WORKER 4 | Zip trên Drive |
| Ngày 8 (18/12) | Chạy demo với `vgg_cnn_frac1_seed0` và model tốt nhất; đo fps; thử ở phòng thuyết trình (ánh sáng) | Demo ≥ 15 fps, chạy ổn định |
| Ngày 15 (25/12) | **Quay video demo dự phòng** (≈ 1 phút: đổi model, bật Grad-CAM, đủ các biểu cảm) | Video trên Drive |
| Ngày 19 (29/12) | Hoàn thiện `report/slides.md` (xuất PDF bằng Marp), gom slide các phần | Slides xong |
| Ngày 20–21 (30–31/12) | Tổ chức tập thuyết trình 2 lần, bấm giờ | |

---

## Mốc kiểm tra (trưởng nhóm kiểm tra, trễ thì xử lý ngay)
| Mốc | Điều kiện | Nếu trễ |
|---|---|---|
| Ngày 3 (13/12) | 5/5 người đã chạy pytest + notebook | Người khác chạy hộ shard đó (`WORKER` của người trễ) |
| Ngày 7 (17/12) | `analyze.py` thấy đủ 36 runs | A chạy bù các run thiếu (resume tự động) |
| Ngày 10 (20/12) | Có đủ bảng/hình RQ1–RQ5 | RQ5 chỉ dùng JAFFE + webcam |
| Ngày 14 (24/12) | Bản nháp Intro/Related/Method (≈ 4 trang) | Họp gấp, chia lại phần viết |
| **Ngày 16 (26/12)** | **Freeze thí nghiệm** | Không chạy thêm, viết với những gì đã có |
| Ngày 19 (29/12) | Report 8–9 trang, đã đọc chéo | |
| Ngày 21 (31/12) | Slides + demo + video dự phòng, đã tập 2 lần | |

## Quy tắc chung
- Mọi số liệu trong report phải lấy từ `results/tables/*.csv` hoặc `report/tables/*.tex` do `analyze.py` sinh ra. **Không chép số tay.**
- Không commit dữ liệu, ảnh mặt, checkpoint, token (đã chặn bằng `.gitignore`; vẫn kiểm tra `git status` trước khi commit).
- Mỗi người làm trên nhánh riêng (`git switch -c <ten>-report`) rồi tạo Pull Request; A review và merge.
