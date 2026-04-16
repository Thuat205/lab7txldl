import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PowerTransformer

# --- ĐỌC DỮ LIỆU ---
df = pd.read_csv(r'D:\ITA105_Lab_7.csv')

# --- BÀI 1: PHÂN TÍCH DỮ LIỆU & SKEWNESS (2đ) ---
print("--- Bài 1: Top 10 cột lệch nhất ---")
numeric_cols = df.select_dtypes(include=[np.number])
skewness = numeric_cols.apply(lambda x: x.skew()).sort_values(ascending=False)
print(skewness.head(10))

# --- BÀI 2: BIẾN ĐỔI DỮ LIỆU NÂNG CAO (2đ) ---
# Tự động lấy cột lệch nhất và cột ít lệch hơn để làm bài
col_high_skew = skewness.index[0] # Cột lệch nhất (thường là SalePrice hoặc LotArea)
col_low_skew = skewness.index[-1] # Cột có giá trị nhỏ hoặc âm/0

print(f"\nĐang biến đổi cột: {col_high_skew} và {col_low_skew}")

# 1. Log transform
df['Log_Transform'] = np.log1p(df[col_high_skew])
# 2. Box-Cox (cho cột dương)
df['BoxCox_Transform'], _ = stats.boxcox(df[col_high_skew] + 1)
# 3. Yeo-Johnson (cho cột có thể có số 0/âm)
pt = PowerTransformer(method='yeo-johnson')
df['Power_Transform'] = pt.fit_transform(df[[col_low_skew]])

# --- BÀI 3: ỨNG DỤNG MÔ HÌNH HÓA (2đ) ---
# Sử dụng 3 biến số bất kỳ để dự báo cột lệch nhất (biến mục tiêu)
X = numeric_cols.iloc[:, :3] 
y = df[col_high_skew]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_b = LinearRegression().fit(X_train, np.log1p(y_train))
pred_log = model_b.predict(X_test)
pred_real = np.expm1(pred_log) 
print(f"--- Bài 3: RMSE thực tế sau dịch ngược: {np.sqrt(mean_squared_error(y_test, pred_real)):.2f}")

# --- BÀI 4: ỨNG DỤNG NGHIỆP VỤ (2đ) ---
df['log_price_index'] = np.log1p(df[col_high_skew])
plt.figure(figsize=(10, 5))
sns.histplot(df['log_price_index'], kde=True, color='green')
plt.title(f"Biểu đồ Log-Index của {col_high_skew}")
plt.show()

# --- BÀI 5: MỞ RỘNG (2đ) ---
print("\n--- Bài 5: Ma trận tương quan của dữ liệu đã biến đổi ---")
print(df[['Log_Transform', 'BoxCox_Transform', 'Power_Transform']].corr())