import os

# Danh sách các thư mục cần tạo theo chuẩn dự án
folders = [
    "configs",
    "data/raw",
    "data/processed",
    "notebooks",
    "src/data",
    "src/features",
    "src/mining",
    "src/models",
    "src/evaluation",
    "src/visualization",
    "scripts",
    "outputs/figures",
    "outputs/tables",
    "outputs/models",
    "outputs/reports"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)
    # Tạo file __init__.py cho các thư mục trong src
    if folder.startswith("src"):
        with open(os.path.join(folder, "__init__.py"), "w") as f:
            pass

print("Đã tạo xong cấu trúc thư mục.")