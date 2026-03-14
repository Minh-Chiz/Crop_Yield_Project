import pandas as pd

class DataCleaner:
    def __init__(self):
        pass

    def clean_and_discretize(self, df):
        """
        Làm sạch dữ liệu và Rời rạc hóa (chia nhóm) các biến liên tục 
        thành các nhãn để dùng cho thuật toán Apriori.
        """
        print("Đang xử lý và rời rạc hóa dữ liệu...")
        df_processed = df.copy()
        
        # 1. Làm sạch: Loại bỏ các dòng bị thiếu dữ liệu ở cột năng suất (Yield)
        df_processed = df_processed.dropna(subset=['hg/ha_yield'])
        df_processed = df_processed[df_processed['hg/ha_yield'] > 0]
        
        # 2. Xử lý kiểu dữ liệu lượng mưa (đôi khi bị lưu dưới dạng chuỗi)
        df_processed['average_rain_fall_mm_per_year'] = pd.to_numeric(
            df_processed['average_rain_fall_mm_per_year'], errors='coerce'
        )
        df_processed['average_rain_fall_mm_per_year'] = df_processed['average_rain_fall_mm_per_year'].fillna(
            df_processed['average_rain_fall_mm_per_year'].median()
        )

        # 3. Rời rạc hóa (Chia thành 3 nhóm: Thấp, Trung bình, Cao) bằng hàm qcut của pandas
        # Rời rạc hóa Năng suất (Yield)
        df_processed['Yield_Level'] = pd.qcut(df_processed['hg/ha_yield'], q=3, labels=['Yield_Low', 'Yield_Medium', 'Yield_High'])
        
        # Rời rạc hóa Nhiệt độ
        df_processed['Temp_Level'] = pd.qcut(df_processed['avg_temp'], q=3, labels=['Temp_Low', 'Temp_Medium', 'Temp_High'])
        
        # Rời rạc hóa Lượng mưa
        df_processed['Rain_Level'] = pd.qcut(df_processed['average_rain_fall_mm_per_year'], q=3, labels=['Rain_Low', 'Rain_Medium', 'Rain_High'])
        
        # Rời rạc hóa Thuốc trừ sâu (Pesticides)
        df_processed['Pest_Level'] = pd.qcut(df_processed['pesticides_tonnes'], q=3, labels=['Pest_Low', 'Pest_Medium', 'Pest_High'])

        print("Hoàn tất! Kích thước dữ liệu sau xử lý:", df_processed.shape)
        return df_processed

    def save_data(self, df, path):
        """Lưu dữ liệu đã xử lý vào thư mục data/processed"""
        df.to_csv(path, index=False)
        print(f"Đã lưu dữ liệu sẵn sàng cho model tại: {path}")