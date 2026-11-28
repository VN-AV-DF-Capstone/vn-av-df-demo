# Hướng dẫn: đưa demo lên Kaggle, tạo cache, chạy thử

Demo chạy thành 3 notebook, vì đĩa một phiên Kaggle không chứa đủ detector cộng 12 công cụ tạo giả. Đo ngày 28/11/2026: ghi lỗi ở khoảng 92 GB.

| Notebook (file) | Làm gì | Đĩa (ước) |
|---|---|---|
| `vn-av-df-demo-detect` (`notebooks/demo_detect.ipynb`) | Kiểm tra video, so với file nhãn JSON | ~20 GB |
| `vn-av-df-demo-lipsync` (`notebooks/demo_lipsync.ipynb`) | ④ source, ⑤ donor, ⑥ both bước 2 | ~45-50 GB |
| `vn-av-df-demo-voice` (`notebooks/demo_voice.ipynb`) | ③ voice, ② sham, trễ tiếng | ~55 GB |

## 1. Đưa code demo lên Kaggle (dataset)

1. Nén cả thư mục `vn-av-df-demo` thành `vn-av-df-demo.zip`, không kèm `__pycache__`.
2. Kaggle → Datasets → mở `linhxm/vn-av-df-demo-code` → **New Version** → bỏ file zip cũ, thêm zip mới → **Create**. Lần đầu thì tạo dataset mới (private) tên `vn-av-df-demo-code`.
3. Kaggle tự giải nén zip. Notebook tìm `src/vnav_demo/app.py` ở mọi mức thư mục của input, nên không cần quan tâm thư mục giải nén ra.

Khi đã có repo GitHub `VN-AV-DF-Capstone/vn-av-df-demo` (public), có thể bỏ input này: notebook tự clone.

## 2. Tạo 3 notebook

Làm lần lượt với từng file `demo_detect.ipynb`, `demo_lipsync.ipynb`, `demo_voice.ipynb`:

1. Create → New Notebook → File → **Import Notebook** → chọn file `.ipynb`.
2. Đổi tên notebook thành `vn-av-df-demo-detect` / `-lipsync` / `-voice`.
3. **Add Input**: `linhxm/vn-av-df-demo-code`. Notebook detect thêm `linhxm/vn-av-df-weights-2seeds`. Notebook lip-sync thêm dataset weight IP-LAP nếu có.
4. Settings → **Internet on**.

## 3. Tạo cache (mỗi notebook một lần, phiên CPU)

1. Add-ons → **Secrets**: thêm `KAGGLE_API_TOKEN` = access token (Kaggle → Settings → API Tokens → Generate New Token) và bật cho notebook. Token kiểu cũ (`kaggle.json`) thì thêm `KAGGLE_USERNAME` và `KAGGLE_KEY`.
2. Cell 2: `ONLY_BUILD_CACHE = True`.
3. Accelerator **None**, rồi **Save Version → Save & Run All**. Không cần mở trình duyệt chờ.
4. Notebook cài từng phần, nén, xoá rồi upload dataset private `vn-av-df-cache-<detect|lipsync|voice>`. Log in thời gian và dung lượng từng phần. Công cụ cài lỗi được ghi lại và bỏ qua.
5. Nên chạy từng notebook một: Kaggle giới hạn số phiên chạy nền cùng lúc.

## 4. Chạy demo

1. Add Input thêm dataset cache của notebook đó, `vn-av-df-cache-<...>`.
2. Cell 2: `ONLY_BUILD_CACHE = False`.
3. Accelerator **GPU T4** (detect chạy được cả CPU, chậm hơn). Chạy lần lượt các cell trong **phiên tương tác**, không dùng Save & Run All.
4. Cell 3 giải nén cache (vài phút). Cell 4 in `Link demo: ...` (gradio.live, lỗi thì trycloudflare.com).
5. Dùng xong thì **Stop session**: link công khai suốt lúc phiên chạy, và mỗi phiên GPU tốn quota riêng.

⑥ both: ở notebook voice tạo ③ voice, kiểu partial → tab "Video giả + nhãn" tải video và file nhãn JSON → notebook lip-sync, chọn "⑥ both (bước 2)", đưa video và file nhãn vào.

Chấm mẫu giả: tải video và nhãn JSON từ notebook tạo giả → notebook detect, tải video lên, nạp nhãn ở mục "Nhãn thật" → Phân tích → tab "Đáp án".

IP-LAP chỉ có weight trên OneDrive: tải tay 2 file `landmarkgenerator_checkpoint.pth`, `renderer_checkpoint.pth`, up thành dataset rồi gắn vào notebook lip-sync. Không gắn thì notebook tự bỏ IP-LAP.

## 5. Đọc kết quả (notebook detect)

- Bên trái: kết luận của M3-R kèm lý do (môi bị vẽ lại, giọng AI, hoặc tiếng lệch môi), điểm / ngưỡng, số model báo AI, độ dài, độ phân giải, độ lệch tiếng-hình.
- Bên phải, các tab: Tổng quan (video có viền ở đoạn nghi ngờ), Đoạn & thời gian, So model (mọi model × 4 câu hỏi, điểm / ngưỡng FPR 5 % trên validation), Miệng & tiếng, Đáp án, Báo cáo JSON.
- Mẫu trễ tiếng: nạp nhãn của nó thì notebook tự tắt sửa độ lệch để thử độ bền. M3-R không được coi trễ tiếng là AI.

## 6. GitHub (khi chạy ổn)

Tạo repo trống `vn-av-df-demo` trong org `VN-AV-DF-Capstone` (public, không thêm README), rồi:

```bash
cd D:/COMP/RESEARCH/Deepfake_VN/vn-av-df-demo
git init -b main
git add .
git status            # kiểm: không có video, weight, *.pt (đã nằm trong .gitignore)
git commit -m "VN-AV-DF demo: detector test and fake generation (Gradio)"
git remote add origin https://github.com/VN-AV-DF-Capstone/vn-av-df-demo.git
git push -u origin main
```
