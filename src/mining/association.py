# src/mining/association.py
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

class AssociationMiner:
    def __init__(self, min_support=0.05, min_confidence=0.5):
        # min_support: Tần suất xuất hiện tối thiểu của tổ hợp (5%)
        # min_confidence: Độ tin cậy tối thiểu của luật (50%)
        self.min_support = min_support
        self.min_confidence = min_confidence

    def mine_rules(self, df, feature_columns):
        """
        Thực hiện tìm luật kết hợp trên các cột đã được rời rạc hóa.
        """
        print("Đang chuẩn bị dữ liệu cho thuật toán Apriori...")
        # Chỉ lấy các cột phân loại (chữ) để đưa vào mô hình
        df_subset = df[feature_columns]
        
        # Biến đổi dữ liệu thành dạng One-Hot (True/False) mà Apriori yêu cầu
        df_encoded = pd.get_dummies(df_subset, dtype=bool)
        
        print(f"Đang tìm các tổ hợp phổ biến (min_support={self.min_support})...")
        # Tìm tập phổ biến
        frequent_itemsets = apriori(df_encoded, min_support=self.min_support, use_colnames=True)
        
        print(f"Đang sinh luật kết hợp (min_confidence={self.min_confidence})...")
        # Sinh luật kết hợp từ tập phổ biến
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=self.min_confidence)
        
        print(f"Hoàn tất! Tìm thấy {len(rules)} luật kết hợp.")
        return rules