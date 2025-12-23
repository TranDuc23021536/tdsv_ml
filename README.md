# MALLORN Astronomical Classification Challenge

## 📋 Tổng Quan Dự Án (Project Overview)

Dự án này xây dựng một hệ thống **Học máy (Machine Learning)** để phân loại tự động các sự kiện **Tidal Disruption Events (TDE)** - hiện tượng hiếm gặp khi một ngôi sao bị hố đen siêu khối lượng xé nát.

Dữ liệu đầu vào là các chuỗi thời gian ánh sáng (light curves) từ các khảo sát thiên văn, bao gồm độ sáng (Flux) đo được qua 6 bộ lọc màu ($u, g, r, i, z, y$) theo thời gian.

**Thách thức chính:**
* **Mất cân bằng dữ liệu (Class Imbalance):** Số lượng mẫu TDE rất ít so với các sự kiện nền (Non-TDE).
* **Dữ liệu thưa và nhiễu (Sparse & Noisy):** Các điểm quan sát không đều theo thời gian và chứa sai số đo lường lớn.

## 🚀 Tính Năng Nổi Bật (Key Features)

* **Advanced Feature Engineering (Cải tiến mô hình):** Áp dụng Xử lý tín hiệu số (DSP) và kiến thức Vật lý thiên văn.
    * **Miền tần số:** Fast Fourier Transform (FFT) để phân biệt tín hiệu tuần hoàn và không tuần hoàn.
    * **Wavelet Transform:** Phân tích đa phân giải (db4) để bắt các đặc điểm cục bộ và entropy của tín hiệu.
    * **Gaussian Process:** Đánh giá độ trơn (smoothness) và biến thiên (variability) của chuỗi thời gian.
    * **Color Evolution:** Mô hình hóa sự thay đổi màu sắc theo thời gian (Blackbody cooling trend).

* **Robust Ensemble Strategy (Kỹ thuật ML):**
    * Kết hợp 3 mô hình SOTA: **LightGBM, XGBoost, CatBoost**.
    * **Weighted Blending:** Tối ưu hóa trọng số mô hình bằng thuật toán **Nelder-Mead** (`scipy.optimize`).
    * **Stacking:** Sử dụng Logistic Regression làm Meta-learner để học từ sai số của các model con.

* **Imbalance Handling (Hiệu suất):**
    * Tối ưu hóa ngưỡng quyết định (Threshold Tuning) dựa trên F1-Score thay vì Accuracy.
    * Sử dụng tham số `scale_pos_weight` và chiến lược Stratified K-Fold Cross-Validation.

## 📂 Cấu Trúc Dự Án (Project Structure)

```text
├── catboost_info/               # Thư mục log tự động của CatBoost
├── data/                        # Thư mục chứa dữ liệu gốc
│
├── [Source Code Pipeline]
├── step1_load_data.py           # Bước 1: EDA & Load dữ liệu
├── step2_feature_engineering.py # Bước 2: Tạo đặc trưng cơ bản
├── step3_model_training.py      # Bước 3: Train model cơ sở & Tối ưu ngưỡng
├── step4_ensemble.py            # Bước 4: Ensemble, Stacking & Tối ưu trọng số
├── step5_advanced_features.py   # Bước 5: Tạo đặc trưng nâng cao (FFT, Wavelet)
│
├── [Generated Data & Features]
├── train_features.csv           # Đặc trưng cơ bản (Train)
├── test_features.csv            # Đặc trưng cơ bản (Test)
├── train_features_advanced.csv  # Đặc trưng nâng cao đã gộp (Train)
├── test_features_advanced.csv   # Đặc trưng nâng cao đã gộp (Test)
│
├── [Models & Artifacts]
├── models.pkl                   # File lưu các model cơ sở (Step 3)
├── models_ensemble.pkl          # File lưu model Ensemble & trọng số tối ưu (Step 4)
├── oof_predictions.npy          # Dự đoán Out-of-Fold (Step 3)
├── oof_predictions_ensemble.npy # Dự đoán Out-of-Fold của Ensemble (Step 4)
├── test_predictions.npy         # Dự đoán tập Test (Step 3)
├── test_predictions_ensemble.npy# Dự đoán tập Test của Ensemble (Step 4)
│
├── [Analysis Images]
├── step1_data_overview.png      # Biểu đồ phân phối dữ liệu
├── step1_lightcurve_examples.png# Hình ảnh mẫu Lightcurve
├── step2_feature_analysis.png   # Phân tích tương quan đặc trưng
├── step3_model_performance.png  # Biểu đồ hiệu suất F1 & Threshold
├── step4_ensemble_analysis.png  # So sánh hiệu suất Ensemble vs Single
├── step5_advanced_features.png  # Đánh giá tầm quan trọng đặc trưng nâng cao
│
├── [Submissions]
├── submission.csv               # Kết quả nộp bài mặc định
├── submission_weighted.csv      # Kết quả Ensemble trọng số (Best Performance)
├── submission_stacking.csv      # Kết quả Stacking
├── submission_simple_avg.csv    # Kết quả trung bình cộng đơn giản
└── submission_thresh_*.csv      # Các file kết quả thử nghiệm với ngưỡng khác nhau
│
└── README.md                    # Tài liệu hướng dẫn dự án
```

## 🛠️ Cài Đặt (Installation)

**Yêu cầu Python 3.8+. Cài đặt các thư viện phụ thuộc:**
```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost scipy matplotlib seaborn tqdm pywavelets
```

## ⚙️ Pipeline Chi Tiết (Detailed Methodology)

### 1️⃣ Bước 1: Khám Phá Dữ Liệu
**File:** `step1_load_data.py`
* Phân tích phân phối lớp (Target distribution) và độ dịch chuyển đỏ (Redshift).
* Trực quan hóa mẫu Lightcurve của TDE và Non-TDE để hiểu đặc điểm dữ liệu.
* **Output:** Sinh ra ảnh `step1_data_overview.png`, `step1_lightcurve_examples.png`.

### 2️⃣ Bước 2: Feature Engineering (Cơ bản)
**File:** `step2_feature_engineering.py`
* Chuyển đổi chuỗi thời gian thô thành dạng bảng (Tabular data) sử dụng thống kê.
* **Đặc trưng:** Mean, Median, Std, Max, Min, Skewness, Kurtosis, Rise time, Decline time.
* **Output:** Sinh ra file `train_features.csv` và `test_features.csv`.

### 3️⃣ Bước 3: Huấn Luyện Mô Hình Cơ Sở (Baseline)
**File:** `step3_model_training.py`
* Huấn luyện mô hình **LightGBM đơn lẻ** trên bộ đặc trưng cơ bản.
* Thực hiện tối ưu ngưỡng (Threshold Optimization) để thiết lập mức hiệu suất nền (Benchmark).
* **Output:** Sinh ra `submission.csv` (kết quả baseline) và biểu đồ `step3_model_performance.png`.

### 4️⃣ Bước 4: Feature Engineering (Nâng cao)
**File:** `step5_advanced_features.py`
* *Lưu ý: File tên là `step5` nhưng cần chạy ở bước này để chuẩn bị dữ liệu nâng cao.*
* Áp dụng các kỹ thuật chuyên sâu:
    * **FFT:** Trích xuất năng lượng tần số (`fft_peak_power`).
    * **Wavelet:** Tính entropy và năng lượng sóng (`wavelet_entropy`).
    * **Gaussian Process:** Đánh giá độ trơn (`gp_smoothness`).
    * **Color Evolution:** Xu hướng thay đổi màu sắc (`color_evolution_trend`).
* **Output:** Sinh ra file `train_features_advanced.csv` và `test_features_advanced.csv`.

### 5️⃣ Bước 5: Xây Dựng & Tối Ưu Mô Hình (Ensemble)
**File:** `step4_ensemble.py`
* Nhận đầu vào từ file CSV được tạo ra ở **Bước 4** (`step5_advanced_features.py`).
* **Huấn luyện:** Kết hợp 3 mô hình LightGBM, XGBoost, CatBoost với Stratified K-Fold.
* **Tối ưu hóa:** Tìm trọng số (Weights) và Ngưỡng (Threshold) tốt nhất bằng thuật toán Nelder-Mead.
* **Output:** Sinh ra file nộp bài `submission_weighted.csv` (kết quả tốt nhất) và các biểu đồ đánh giá.

## 📊 Kết Quả & Đánh Giá (Results)

### **Mô hình được đánh giá dựa trên metric F1-Score (do dữ liệu mất cân bằng).**

| Model Strategy | F1-Score (CV) | Ghi chú|
|-|-|-|
|LightGBM (Single)|~0.625|Baseline tốt, tốc độ nhanh|
|Weighted Ensemble |~0.714|Hiệu suất tốt nhất (Recommended)| 
|Stacking|~0.698|Ổn định, tránh overfitting| 

### **Biểu đồ phân tích:**

* **step4_ensemble_analysis.png:** So sánh hiệu suất các phương pháp Ensemble và phân phối dự đoán OOF.

* **step3_model_performance.png:** Đường cong F1-Score theo các ngưỡng (Thresholds).

* **step5_advanced_features.png:** Đánh giá mức độ quan trọng của các đặc trưng (Feature Importance).

## 🔮 Hướng Phát Triển (Future Work)

* **Deep Learning:** Thử nghiệm các kiến trúc RNN (LSTM/GRU) hoặc Transformer để xử lý trực tiếp chuỗi thời gian mà không cần trích xuất đặc trưng thủ công.

* **Data Augmentation:** Sử dụng Gaussian Process để sinh thêm các mẫu TDE giả lập nhằm cân bằng dữ liệu tốt hơn.

* **Real-time Inference:** Tối ưu hóa pipeline để dự đoán thời gian thực cho các luồng dữ liệu từ kính thiên văn.

## ✍️ Tác Giả

**Nhóm thực hiện: Nhóm 17**

* **Trần Gia Khánh** - 23021600
* **Trần Mạnh Đức** - 23021536
* **Đào Danh Hào** - 23021544

---

### ⚠️ Hướng dẫn chạy (Execution Order)

*Để tái lập toàn bộ kết quả từ Baseline đến Final Ensemble, vui lòng chạy lần lượt 5 file theo đúng thứ tự logic sau (Lưu ý: Step 5 chạy trước Step 4):*

```bash
# 1. Khám phá và chuẩn bị dữ liệu
python step1_load_data.py

# 2. Tạo đặc trưng thống kê cơ bản (Basic Feature Engineering)
# Output: train_features.csv, test_features.csv
python step2_feature_engineering.py

# 3. Huấn luyện Baseline Model (LightGBM đơn lẻ)
# Mục đích: Đánh giá hiệu suất trên đặc trưng cơ bản để làm mốc so sánh.
# Output: submission.csv, step3_model_performance.png
python step3_model_training.py

# 4. Tạo đặc trưng nâng cao (Advanced Feature Engineering)
# Lưu ý: BẮT BUỘC chạy bước này trước Step 4 để tạo file *_advanced.csv
# Output: train_features_advanced.csv, test_features_advanced.csv
python step5_advanced_features.py

# 5. Huấn luyện Ensemble Model (Final Submission)
# Mục đích: Kết hợp đặc trưng nâng cao và chạy 3 model (LGBM, XGB, CatBoost).
# Output: submission_weighted.csv (Best Result)
python step4_ensemble.py
```