# Dự đoán Nguy cơ Mắc Bệnh Ung thư Phổi (Lung Cancer Risk Prediction)

Dự án môn học Machine Learning (MAT3533) — Trường Đại học Khoa học Tự nhiên (VNU-HUS), Nhóm 13.

## Tổng quan
- **Bài toán chính:** Phân loại nhị phân nguy cơ mắc bệnh ung thư phổi (`lung_cancer_risk`: `0` – Nguy cơ thấp, `1` – Nguy cơ cao) và bài toán mở rộng **hồi quy điểm nguy cơ liên tục** dựa trên hàm quyết định của SVM (`decision_function`).
- **Dữ liệu:** `data/raw/lung_cancer.csv` (**5.000 bản ghi**, **29 thuộc tính đầu vào** gồm 12 biến số liên tục/đếm, 14 biến nhị phân và 3 biến lựa chọn đa mức `1..5`). Sau khi loại bỏ 26 bản ghi vi phạm logic tuổi (`smoking_years >= age` hoặc `education_years > age - 5`) và áp dụng `OneHotEncoder(drop='first')` + `StandardScaler`, tập dữ liệu sạch có kích thước **4.974 mẫu × 38 đặc trưng**.
- **Quy trình thực hiện:**
  - **2.1 Tiền xử lý:** Khảo sát cấu trúc, kiểm tra lỗi logic, One-Hot Encoding, chuẩn hóa `StandardScaler` / `MinMaxScaler`.
  - **2.2 Phân tích & Giảm chiều:** So sánh `PCA` và `TruncatedSVD` với 5 thành phần chính (10 cặp trực quan hóa 2D), đánh giá phương sai giải thích và tương quan với đầu ra.
  - **2.3 Phân cụm không giám sát:** `K-Means` và đối chiếu `GMM (EM)` ($k = 2..6$), đánh giá bằng `Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`, `ARI`, `NMI`, `Purity` và trực quan hóa phân biệt đồng thời cụm (màu sắc) & nhãn thực tế (hình dạng).
  - **2.4 Phân loại & Hồi quy mở rộng:**
    - Đánh giá 04 mô hình từ 03 nhóm (`GaussianNB`, `DecisionTreeClassifier`, `LogisticRegression`, `SVC RBF`) trên 3 tỷ lệ `4:1`, `7:3`, `6:4`, so sánh không gian gốc (38D) vs giảm chiều PCA (13D), phân tích Overfit & Regularization.
    - Đánh giá tương quan Dự đoán – Thực tế (`Confusion Matrix`, `ROC-AUC`, `MCC`, `Cohen's Kappa`, `Pearson r`, `Brier Score`).
    - Chuyển đổi bài toán về hồi quy trên `SVC(kernel='rbf').decision_function`, so sánh `Ridge`, `SVR (RBF)` và `RandomForestRegressor` giữa 38D nguyên bản và 13D giảm 1/3 chiều.

## Cấu trúc thư mục
- `data/raw/lung_cancer.csv` — Dữ liệu gốc (5.000 mẫu, 30 cột).
- `notebooks/Final_Lung_Cancer_Prediction.ipynb` — Notebook thực thi toàn bộ pipeline 2.1 – 2.4.
- `reports/figures/` — 12 biểu đồ kết quả xuất tự động từ notebook.
- `reports/tables/` — 13 bảng số liệu CSV xuất tự động từ notebook.
- `reports/Bao_cao.md` & `reports/Bao_cao.docx` — Báo cáo tiểu luận chi tiết.

## Cài đặt môi trường & Chạy lại
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab notebooks/Final_Lung_Cancer_Prediction.ipynb
```
