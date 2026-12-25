# Phân loại tin y tế tiếng Việt

Ứng dụng dùng PhoBERT + CNN đa tỉ lệ + Attention để dự đoán nhãn tin giả hoặc tin thật. LIME ước lượng ảnh hưởng của từng từ. Occlusion đo mức thay đổi xác suất khi bỏ từng cụm từ. Kết quả phản ánh dự đoán của mô hình, không thay thế việc kiểm chứng thông tin y tế.

## Chạy demo trên Windows

Cài Python 3.11, Git và Git LFS. Khi tải từ GitHub, dùng Git để clone và mở PowerShell trong thư mục dự án.

```powershell
git lfs install
git lfs pull
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.api
```

Mở [giao diện](http://127.0.0.1:8000/) và [trạng thái mô hình](http://127.0.0.1:8000/health). Những lần sau có thể chạy `start_website.cmd`. Ứng dụng tự chọn CUDA khi PyTorch hỗ trợ GPU, nếu không sẽ dùng CPU. Máy thử nghiệm dùng PyTorch 2.8.0 với CUDA 12.8. Lần phân tích đầu tiên cần nạp trọng số vào bộ nhớ.

Giao diện đã được build sẵn. Sau khi cài thư viện và tải đủ trọng số, phần phân loại và giải thích tại máy chạy ngoại tuyến. Tệp `model/best_model.pt` phải có 544.813.079 byte. Nếu chỉ có vài dòng văn bản, chạy lại `git lfs pull`.

## Cấu hình và quyền riêng tư

Gemini là tùy chọn. Sao chép `.env.example` thành `.env` và điền `GEMINI_API_KEY` tại máy. Chỉ khi người dùng đồng ý trên localhost, ứng dụng mới gửi cụm từ thuộc danh sách cho phép cùng loại diễn đạt để nhận xét. Giữ khóa ngoài Git.

Các báo cáo có thể chứa nội dung nhập và được ghi vào `outputs/demo/`. Chỉ dùng máy chủ này trong môi trường cục bộ. Không công khai máy chủ khi chưa bổ sung kiểm soát truy cập.

## Kết quả

Trên 8.759 mẫu xác thực, mô hình đạt độ chính xác 98,90% và Macro F1 98,88%. Trên 260 câu thử thách do nhóm xây dựng, mô hình dự đoán đúng 188 câu (72,31%). Hai bộ dữ liệu có mục đích đánh giá khác nhau.

| Thư mục | Nội dung |
| --- | --- |
| `src/` | API FastAPI, tiền xử lý, mô hình và giải thích |
| `model/` | Trọng số tốt nhất, cấu hình PhoBERT và tokenizer |
| `frontend/` | Mã React, Vite và giao diện đã build |
| `data/demo_challenge/` | Các câu thử thách có nhãn tham chiếu |
| `results/` | Chỉ số xác thực, ma trận nhầm lẫn và lịch sử huấn luyện |
| `training/` | Mã nghiên cứu, cấu hình và notebook Colab của dự án chính |
| `tests/` | Kiểm thử API, suy luận và giải thích |

Mã nghiên cứu giữ các biến thể phục vụ đối chiếu. Demo chỉ dùng kiến trúc kết hợp với trọng số ở vòng huấn luyện đầu tiên. Thư mục `training/` là dự án riêng. Chạy các lệnh nghiên cứu từ trong thư mục đó. Dữ liệu huấn luyện, các dự đoán tham chiếu và gói Colab cũ không được phân phối kèm. Notebook cần gói dữ liệu tương ứng nếu muốn huấn luyện lại.

## Kiểm thử và phát triển

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Hai lệnh npm chỉ cần khi sửa giao diện. Kiểm thử tích hợp sử dụng trọng số thật và không gọi Gemini.

## Nguồn mô hình

Mô hình được tinh chỉnh từ [PhoBERT-base-v2 của VinAI](https://huggingface.co/vinai/phobert-base-v2). Khi phân phối lại, cần kiểm tra các điều khoản áp dụng cho mô hình nền và dữ liệu của nhóm.
