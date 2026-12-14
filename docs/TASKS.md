# Giao việc

| Thành viên | Task |
|---|---|
| **Vũ Thường Tín** (trưởng nhóm) | Điều phối nhóm; **chụp webcam set ngay** bằng `demo/app.py` (xem mục *Webcam set*), gửi `webcam_set/` cho Vũ qua Drive riêng; chạy demo với model tốt nhất; quay video demo dự phòng; duyệt report; trình bày mở đầu + demo |
| **Lê Xuân Nhật Khôi** | ✅ Kaggle `WORKER = 0, 2`. ✅ (Tín đã chạy) Grad-CAM trên checkpoint mới. **Còn:** kiểm chứng 22 tài liệu tham khảo trong `report/refs.bib`; xem `results/figures/rq4_*.png` và lưới ảnh lỗi `results/errors/*_gallery.png` (lấy trên Drive), phân loại 30 ảnh sai (xem mục *Phân tích lỗi*); viết ghi chú RQ1, RQ2, RQ4 từ `report/tables/` và `results/`; tự làm slides RQ1, RQ2, RQ4; trình bày RQ1, RQ2, RQ4 |
| **Bùi Nguyễn Vũ** | ✅ Kaggle `WORKER = 1, 3`. ✅ (Tín đã làm) ghép `runs_fair`, chạy `analyze.py`, commit bảng và hình. **Còn:** viết ghi chú RQ3; chạy RQ5 trên webcam set khi nhận được, bằng checkpoint `runs_fair/final/*_frac1_seed*/best.pt` (lấy `runs_fair.zip` trên Drive); viết ghi chú RQ5; tự làm slides RQ3, RQ5; trình bày RQ3, RQ5 |
| **Đoàn Phương Khang** | ✅ Train lại theo quy trình công bằng (48 run). **Còn:** đưa report lên Overleaf (đã có bảng `report/tables/` và hình `results/figures/` từ kết quả mới; mục Method đã cập nhật quy trình mới), hoàn thiện Intro, Related Work; viết Results, Discussion, Conclusion, Abstract từ ghi chú của Khôi và Vũ (thay các `\todo`); ghép slides (`report/slides.md`), làm slide mở đầu, phương pháp, kết luận; trình bày phương pháp + kết luận |

## Kết quả pilot (để viết nháp ngay)

Grid đầu (32 run + CLIP) đã chạy xong. Bảng, hình và Grad-CAM của nó nằm ở `results/pilot/`: `tables/*.csv`, `tex/*.tex`, `figures/*.png|pdf`, `rq4/*.csv`, `errors/*.csv`. Dùng để viết **nháp** ghi chú và dàn ý; số cuối cùng trong report phải lấy từ kết quả quy trình công bằng.

Phát hiện chính của pilot:
- RQ1: ViT-S, ConvNeXt-T và CNN train từ đầu ngang nhau (khoảng 87%); ResNet-18 thấp hơn (85,9%); CLIP probe 84,0%, zero-shot 43,0%.
- RQ2: với 1% dữ liệu, CLIP probe đạt 76% so với 57–60% của CNN và ResNet-18; từ 25% dữ liệu trở lên thì CNN vượt CLIP.
- RQ3: confusion của model tương quan mạnh với bất đồng của người gán nhãn (Spearman 0,71–0,76); accuracy từ khoảng 60% ở ảnh người gán nhãn bất đồng nhiều lên khoảng 97% ở ảnh họ đồng thuận.
- Lỗi: khoảng 80% ảnh đoán sai có ít nhất một người gán nhãn chọn giống model; lỗi lớn nhất là sadness → neutral (khoảng 1/4 số lỗi). Tập test có ảnh gần trùng nhau (cùng một khuôn mặt), nên đưa vào Limitations.

## Phân tích lỗi (Khôi)

```bash
python scripts/error_gallery.py --runs runs/vit_small_frac1_seed0 runs/vgg_cnn_frac1_seed0 \
    runs/resnet18_frac1_seed0 runs/convnext_tiny_frac1_seed0
```

Lưới ảnh của pilot đã có sẵn: Tín upload `results/pilot/errors/*_gallery.png` lên Drive, Khôi xem ngay không cần chạy gì. Muốn tự chạy (ví dụ trên checkpoint mới) thì cần `runs/` (giải nén các zip kết quả từ Drive vào thư mục gốc) và `data/` (`bash scripts/download_data.sh`). Model đầu tiên được phân tích; các model sau chỉ dùng để đếm lỗi chung. Kết quả ở `results/errors/`: `*_pairs.csv` (các cặp nhầm lẫn, tỉ lệ có người gán nhãn đồng ý với model), `*_errors.csv` (từng ảnh sai), `*_gallery.png` (30 ảnh sai tự tin nhất). File ảnh chứa khuôn mặt FER2013, **chỉ chia sẻ qua Drive**, không commit. Việc cần làm: xem 30 ảnh, xếp mỗi ảnh vào một nhóm (nhãn mơ hồ, nhãn sai, biểu cảm yếu, che khuất hoặc góc nghiêng, ảnh trùng...), đếm số ảnh mỗi nhóm, chọn 1 hình đưa vào report.

## Webcam set (Tín)

Không phụ thuộc vào kết quả train: ảnh lưu ra là ảnh khuôn mặt gốc, nhãn là phím bấm, không phải dự đoán của model.

```bash
.venv/bin/python demo/app.py --checkpoints runs_fair/final/vit_small_frac1_seed2/best.pt
```

Bấm `c` để bật chế độ chụp, rồi bấm phím theo biểu cảm **đang diễn**: `0` neutral, `1` happiness, `2` surprise, `3` sadness, `4` anger, `5` disgust, `6` fear, `7` contempt. Ảnh vào `webcam_set/<cảm xúc>/`. Mục tiêu: 4 người × 8 cảm xúc × 10–15 ảnh, đổi góc và ánh sáng. Cần mọi người đồng ý; không đưa lên git. JAFFE bỏ (phải xin cấp phép, không kịp).

Chụp xong, một lệnh làm hết phần còn lại của RQ5 (chạy 12 checkpoint, sinh bảng `rq5.tex`, build lại report):

```bash
bash scripts/finish_rq5.sh
```

Phần RQ5 không cần ảnh webcam đã chạy sẵn bằng `scripts/rq5.py`: tốc độ trên laptop (`rq5_speed.tex`) và độ bền khi ảnh tối, chói, mờ, nhiễu, ở xa, nghiêng đầu, che mắt, che miệng (`rq5_robustness.tex`, `rq5_occlusion.tex`, hình `rq5_robustness`).

## Quy trình train công bằng (thay cho grid đầu)

Grid đầu dùng công thức riêng cho từng model (số epoch, learning rate, batch size, dropout, kích thước ảnh khác nhau), nên so sánh RQ1 chưa công bằng. Grid đó giờ chỉ là **pilot**. Quy trình mới (`configs/fair/`, `scripts/run_fair.py`):

- Mọi model dùng chung: 30 epoch tối đa, batch 64, AdamW, weight decay 0.05, warmup + cosine, label smoothing 0.1, dropout 0.1, cùng augmentation, early stopping patience 8 trên val. ResNet-18 và ConvNeXt-T cùng 128px.
- Chỉ learning rate được chọn riêng cho từng model, từ **cùng một lưới** `[3e-5, 1e-4, 3e-4, 1e-3]`, theo **accuracy trên val** (seed 0). Sau đó train thêm seed 1, 2 với learning rate đã chọn, nên mọi model đều có 3 seed. Test không bao giờ dùng để chọn.
- RQ2 (1/5/10/25%) của CNN và ResNet-18 chạy lại theo cùng công thức, với learning rate đã chọn trên toàn bộ dữ liệu.
- CLIP giữ nguyên kết quả cũ (linear probe đã chọn C trên val).

### Chạy trên máy GPU riêng (Khang)

Cần: máy Linux có GPU NVIDIA, Python ≥ 3.10, và **một trong hai**: token Kaggle tại `~/.kaggle/kaggle.json` (Kaggle → Settings → API → Create New Token) hoặc sẵn file `fer2013.csv`.

**Bắt đầu** (một lệnh, tự làm hết: kiểm tra GPU, tải code, cài môi trường, tải và kiểm tra dữ liệu, rồi train chạy nền):

```bash
curl -fsSL https://raw.githubusercontent.com/Nituv05/Introduction-to-AI-Project/main/scripts/train_fair_oneclick.sh -o train_fair.sh
bash train_fair.sh
# nếu không có token Kaggle:  FER2013_CSV=/đường/dẫn/fer2013.csv bash train_fair.sh
# nếu máy có nhiều GPU, chọn card:  GPU=1 bash train_fair.sh
```

Khi thấy dòng `Training started` là có thể tắt terminal hoặc SSH, train vẫn chạy. Mất khoảng 4–5 tiếng.

**Theo dõi** (chạy trong cùng thư mục với lệnh trên):

| Lệnh | Làm gì |
|---|---|
| `bash Introduction-to-AI-Project/scripts/train_fair_oneclick.sh status` | Tiến độ `Runs done: x / 48`, learning rate đã chọn, bộ nhớ GPU |
| `bash Introduction-to-AI-Project/scripts/train_fair_oneclick.sh log` | Xem log trực tiếp (Ctrl+C chỉ thoát xem, không dừng train) |
| `bash Introduction-to-AI-Project/scripts/train_fair_oneclick.sh stop` | Dừng train |

- **Xong** khi `status` báo `FINISHED`: upload file `Introduction-to-AI-Project/runs_fair.zip` lên Drive nhóm.
- **Bị ngắt** (máy khởi động lại, đã `stop`...): chạy lại `bash train_fair.sh`, run nào xong rồi được giữ và bỏ qua.
- Mỗi run giới hạn tối đa **10GB** GPU (đổi bằng `MAX_GPU_GB=...`). **Không đổi batch size** để giữ công bằng. Nếu bị lỗi out of memory, gặp `ERROR`, hoặc `Runs done` đứng yên quá 1 tiếng thì gửi kết quả `status` vào nhóm.

Gom kết quả (Vũ): giải nén `runs_fair.zip` (hoặc cả 3 zip Kaggle) vào thư mục gốc, tạo ra `runs_fair/`, rồi chạy
`python scripts/run_fair.py --assemble runs_paper --main-runs runs` và `python scripts/analyze.py --runs runs_paper`.

Mọi số trong report và slides lấy từ `report/tables/` hoặc `results/tables/` do `analyze.py` sinh ra, không chép tay.
