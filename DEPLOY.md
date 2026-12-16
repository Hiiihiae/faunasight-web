# Hướng dẫn đưa **FaunaSight** lên mạng (HTTPS miễn phí 24/7)

Thư mục `FaunaSight_Web/` là web tĩnh hoàn toàn (HTML/CSS/JS + ONNX Runtime Web + PWA), không cần server Python hay GPU khi vận hành.

---

## Cách 1: GitHub Pages (Khuyên dùng — Hỗ trợ file model ~47 MB trực tiếp)

GitHub Pages cho phép file đơn lẻ tối đa **100 MB** (vừa vặn cho `models/faunanet_384.onnx` ~47 MB) và không giới hạn thời gian hoạt động.

1. Tạo một repository mới trên GitHub (ví dụ: `faunasight-web`).
2. Đẩy toàn bộ **nội dung bên trong thư mục `FaunaSight_Web/`** lên nhánh `main` (để `index.html`, `manifest.json`, `sw.js`, `models/` nằm ngay ở thư mục gốc của repo, hoặc vào nhánh `gh-pages` / thư mục `/docs`):
   ```powershell
   cd "c:\Users\sonso\PythonCode\AI train\CNN\FaunaSight_Web"
   git init
   git add .
   git commit -m "Deploy FaunaSight FaunaNet-384 PWA"
   git branch -M main
   git remote add origin https://github.com/<TEN_TAI_KHOAN>/faunasight-web.git
   git push -u origin main
   ```
3. Trên GitHub, mở **Settings → Pages**:
   - **Source:** `Deploy from a branch`
   - **Branch:** `main` / `/ (root)` → bấm **Save**.
4. Sau 1–2 phút, trang web sẽ chạy tại `https://<TEN_TAI_KHOAN>.github.io/faunasight-web/`.

---

## Cách 2: Cloudflare Pages (Tốc độ CDN cực nhanh)

1. Đăng nhập [Cloudflare Dashboard](https://dash.cloudflare.com/) → **Workers & Pages → Create → Pages**.
2. Chọn **Direct Upload** (kéo thả thư mục `FaunaSight_Web/`) hoặc **Connect to Git** (chọn repo, đặt **Build output directory** là `/` hoặc `FaunaSight_Web` nếu đẩy cả repo cha).

> [!IMPORTANT]
> **Lưu ý về giới hạn file của Cloudflare Pages:** Cloudflare Pages giới hạn mỗi file tĩnh tối đa **25 MiB**. Vì `models/faunanet_384.onnx` khoảng ~47 MB (lớn hơn 25 MiB), nếu deploy trực tiếp bằng Cloudflare Pages, bước upload sẽ báo lỗi file vượt quá 25 MiB.
> - **Cách xử lý nhanh nhất:** Dùng **GitHub Pages** (Cách 1, giới hạn 100 MB/file), hoặc
> - **Nếu bắt buộc dùng Cloudflare Pages:** Upload `faunanet_384.onnx` lên **Cloudflare R2** (bật CORS cho domain Pages) hoặc Hugging Face Hub rồi đổi `MODEL_URL` trong `app.js` trỏ tới link R2 đó.

---

## Cài đặt & chạy Offline trên điện thoại (PWA)

1. Mở link `https://...` bằng **Chrome (Android)** hoặc **Safari (iPhone)** ở nơi có mạng lần đầu tiên.
2. Đợi thanh tiến trình tải mô hình hoàn tất và hiện trạng thái **`Đã sẵn sàng chạy Offline`**.
3. Cài ra màn hình chính:
   - **Android (Chrome):** Menu `⋮` → **Thêm vào màn hình chính / Cài đặt ứng dụng**.
   - **iPhone (Safari):** Nút **Chia sẻ (Share)** → **Thêm vào MH chính (Add to Home Screen)**.
4. Sau khi đã cache xong, bạn có thể bật **Chế độ máy bay (Offline)** và mở biểu tượng **FaunaSight** để nhận diện bình thường.
