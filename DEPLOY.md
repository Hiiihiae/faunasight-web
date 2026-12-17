# Hướng dẫn đưa **FaunaSight** lên mạng (HTTPS miễn phí 24/7)

Thư mục `FaunaSight_Web/` là web tĩnh hoàn toàn (HTML/CSS/JS + Web Worker + ONNX Runtime Web + PWA), suy luận 36 lớp trực tiếp trên thiết bị với **FaunaNet-384** (kèm chế độ giãn nhịp thông minh, chạm để quét, và soi bản đồ nhiệt / feature map `Layer` `inferno`), không cần server Python hay GPU khi vận hành.

---

## Cách 1: GitHub Pages (Khuyên dùng — Hỗ trợ file model ~47 MB trực tiếp)

GitHub Pages cho phép file đơn lẻ tối đa **100 MB** (vừa vặn cho `models/faunanet_384.onnx` ~47 MB) và không giới hạn thời gian hoạt động.

1. Tạo một repository mới trên GitHub (ví dụ: `faunasight-web`).
2. Đẩy toàn bộ **nội dung bên trong thư mục `FaunaSight_Web/`** lên nhánh `main`:
   ```powershell
   cd "c:\Users\sonso\PythonCode\AI train\CNN\FaunaSight_Web"
   git add .
   git commit -m "Update FaunaSight 36-class + Worker + Layer viz"
   git push
   ```
3. Trên GitHub, mở **Settings → Pages**:
   - **Source:** `Deploy from a branch`
   - **Branch:** `main` / `/ (root)` → bấm **Save**.
4. Sau 1–2 phút, trang web sẽ chạy tại `https://<TEN_TAI_KHOAN>.github.io/faunasight-web/`.

---

## Cách 2: Cloudflare Pages (Tốc độ CDN cực nhanh)

1. Đăng nhập [Cloudflare Dashboard](https://dash.cloudflare.com/) → **Workers & Pages → Create → Pages**.
2. Chọn **Direct Upload** (kéo thả thư mục `FaunaSight_Web/`) hoặc **Connect to Git**.

> [!IMPORTANT]
> **Lưu ý về giới hạn file của Cloudflare Pages:** Cloudflare Pages giới hạn mỗi file tĩnh tối đa **25 MiB**. Vì `models/faunanet_384.onnx` khoảng ~47 MB (lớn hơn 25 MiB), hãy dùng **GitHub Pages** (giới hạn 100 MB/file), hoặc đưa `.onnx` lên Cloudflare R2 rồi trỏ `MODEL_URL` trong `app.js`.

---

## Cài đặt & chạy Offline trên điện thoại (PWA)

1. Mở link `https://...` bằng **Chrome (Android)** hoặc **Safari (iPhone)** lần đầu tiên.
2. Đợi thanh tiến trình tải mô hình hoàn tất và hiện trạng thái **`Đã sẵn sàng chạy Offline`**.
3. Cài ra màn hình chính:
   - **Android (Chrome):** Menu `⋮` → **Thêm vào màn hình chính / Cài đặt ứng dụng**.
   - **iPhone (Safari):** Nút **Chia sẻ (Share)** → **Thêm vào MH chính (Add to Home Screen)**.
4. Sau khi đã cache xong (`faunasight-v5`), ứng dụng chạy hoàn toàn offline ngay cả khi bật chế độ máy bay.
