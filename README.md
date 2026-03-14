# Dự án Khai phá dữ liệu: Dự báo năng suất cây trồng 🌾

## 📌 Thông tin dự án
- **Học phần:** Khai phá dữ liệu
- **Giảng viên hướng dẫn:** ThS. Lê Thị Thùy Trang, Thầy Nguyễn Duy Khương
## 👥 Thành viên nhóm
| STT | Họ và Tên | Mã Sinh Viên | Vai trò |
|---|---|---|---|
| 1 | Vũ Ngọc Bảo | 1771020079 | Trưởng nhóm, Code chính |
| 2 | Nguyễn Đức Mạnh | 1771020456 | Phân tích EDA, Viết báo cáo |
| 3 | Hoàng Minh Chí | 1771020096 | Chạy mô hình |
| 4 | Trần Tiến Quang | 1771020569 | Viết báo cáo |
---

## 1. Giới thiệu
Đây là bài tập lớn môn Khai phá dữ liệu. Dự án tập trung vào việc phân tích, khai phá tri thức và xây dựng mô hình học máy để dự báo năng suất cây trồng dựa trên các yếu tố môi trường (nhiệt độ, lượng mưa) và lượng thuốc trừ sâu.

**Mục tiêu chính:**
- Tìm ra các quy luật (Luật kết hợp) giữa điều kiện tự nhiên và năng suất.
- Phân cụm các vùng trồng trọt theo đặc điểm khí hậu.
- Xây dựng mô hình Hồi quy (Baseline vs XGBoost) để dự báo năng suất.

## 2. Cấu trúc thư mục
Dự án được tổ chức theo tiêu chuẩn module hóa:
```text
CROP_YIELD_PROJECT/
│
├── configs/             # Chứa file tham số params.yaml
├── data/
│   ├── raw/             # Dữ liệu gốc (yield_df.csv)
│   └── processed/       # Dữ liệu sau khi làm sạch và rời rạc hóa
├── notebooks/           # Các file Jupyter Notebook chạy từng bước
│   ├── 01_eda.ipynb
│   ├── 02_preprocess.ipynb
│   ├── 03_mining.ipynb
│   ├── 04_clustering.ipynb
│   └── 05_modeling.ipynb
├── src/                 # Chứa mã nguồn logic chính của dự án
│   ├── data/            # Module làm sạch và tải dữ liệu
│   ├── mining/          # Module khai phá (Apriori, K-Means)
│   └── models/          # Module huấn luyện mô hình (Ridge, XGBoost)
├── README.md            # File hướng dẫn này
└── requirements.txt     # Danh sách các thư viện cần thiết
```
## 3. Hướng dẫn cài đặt và chạy dự án
**Bước 1: Cài đặt môi trường**  
Mở terminal tại thư mục gốc của dự án và chạy lệnh sau để cài đặt các thư viện cần thiết:
```
pip install -r requirements.txt
```
**Bước 2: Chuẩn bị dữ liệu**  
Tải file `yield_df.csv` (Dataset Crop Yield từ Kaggle) và đặt vào thư mục `data/raw/`.  
Tải bộ dữ liệu gốc tại: [Crop Yield Dataset](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset/data).  
Tạo thư mục `data/raw/` (nếu chưa có) và dán file vừa tải vào đó.

**Bước 3: Chạy Pipeline**  
Mở và chạy lần lượt các file trong thư mục `notebooks/` theo thứ tự từ `01` đến `05` để xem toàn bộ quá trình Khám phá, Tiền xử lý, Khai phá và Huấn luyện mô hình.

## 4. Kết quả nổi bật
**Mô hình dự báo:** Thuật toán XGBoost cho kết quả vượt trội với sai số MAE thấp hơn đáng kể so với mô hình Baseline (Ridge Regression).

**Khai phá tri thức:** Đã tìm ra các tổ hợp điều kiện tối ưu mang lại năng suất cao thông qua thuật toán Apriori và K-Means. Chi tiết vui lòng xem trong Báo cáo tổng kết.
