# src/models/supervised.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb

class YieldPredictor:
    def __init__(self):
        # 1. Khai báo các cột dữ liệu
        self.num_features = ['average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']
        self.cat_features = ['Area', 'Item']
        
        # 2. Tạo bộ Tiền xử lý tự động (Chuẩn hóa số và Mã hóa chữ thành số)
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), self.num_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), self.cat_features)
            ])
        
        # 3. Khởi tạo Mô hình Baseline (Cơ sở)
        self.baseline_model = Pipeline([
            ('preprocessor', self.preprocessor),
            ('regressor', Ridge())
        ])
        
        # 4. Khởi tạo Mô hình Mạnh (XGBoost)
        self.strong_model = Pipeline([
            ('preprocessor', self.preprocessor),
            ('regressor', xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42))
        ])

    def prepare_data(self, df):
        print("Đang chia dữ liệu thành tập Huấn luyện (Train) và tập Kiểm tra (Test)...")
        # Xóa dữ liệu lỗi
        df = df.dropna(subset=['hg/ha_yield'])
        df['average_rain_fall_mm_per_year'] = pd.to_numeric(df['average_rain_fall_mm_per_year'], errors='coerce').fillna(df['average_rain_fall_mm_per_year'].median())
        
        # Tách X (đặc trưng) và y (mục tiêu cần dự đoán)
        X = df[self.num_features + self.cat_features]
        y = df['hg/ha_yield']
        
        # Chia 80% để học, 20% để thi (test)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        print(f"Kích thước tập Train: {X_train.shape[0]} mẫu, tập Test: {X_test.shape[0]} mẫu.")
        return X_train, X_test, y_train, y_test

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        # Huấn luyện Baseline
        print("\n1. Đang huấn luyện mô hình Baseline (Ridge Regression)...")
        self.baseline_model.fit(X_train, y_train)
        y_pred_base = self.baseline_model.predict(X_test)
        
        mae_base = mean_absolute_error(y_test, y_pred_base)
        rmse_base = np.sqrt(mean_squared_error(y_test, y_pred_base))
        print(f"-> Kết quả Baseline - MAE: {mae_base:.2f} | RMSE: {rmse_base:.2f}")

        # Huấn luyện XGBoost
        print("\n2. Đang huấn luyện mô hình Mạnh (XGBoost)...")
        self.strong_model.fit(X_train, y_train)
        y_pred_strong = self.strong_model.predict(X_test)
        
        mae_strong = mean_absolute_error(y_test, y_pred_strong)
        rmse_strong = np.sqrt(mean_squared_error(y_test, y_pred_strong))
        print(f"-> Kết quả XGBoost - MAE: {mae_strong:.2f} | RMSE: {rmse_strong:.2f}")

        return y_pred_base, y_pred_strong