# src/mining/clustering.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

class RegionClustering:
    def __init__(self, n_clusters=3, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        # Khởi tạo công cụ chuẩn hóa dữ liệu
        self.scaler = StandardScaler()
        # Khởi tạo thuật toán K-Means
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)

    def cluster_regions(self, df):
        print("Đang tổng hợp dữ liệu theo từng Quốc gia/Vùng (Area)...")
        # Gom nhóm theo quốc gia và tính giá trị trung bình của các chỉ số
        region_data = df.groupby('Area')[['average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp', 'hg/ha_yield']].mean().reset_index()

        print("Đang chuẩn hóa dữ liệu để các chỉ số có cùng thang đo...")
        # Lấy các đặc trưng thời tiết, thuốc trừ sâu để phân cụm (không dùng năng suất để phân cụm)
        features = ['average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']
        X = region_data[features]
        # Chuẩn hóa (Z-score)
        X_scaled = self.scaler.fit_transform(X)

        print(f"Đang phân thành {self.n_clusters} cụm bằng thuật toán K-Means...")
        # Chạy thuật toán và dán nhãn cụm cho từng quốc gia
        region_data['Cluster'] = self.kmeans.fit_predict(X_scaled)

        print("Hoàn tất phân cụm!")
        return region_data