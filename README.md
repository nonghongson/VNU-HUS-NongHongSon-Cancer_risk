# Dự đoán Nguy cơ Mắc Bệnh Ung thư Phổi (Lung Cancer Risk Prediction)

Dự án môn học **Machine Learning (MAT3533)** — Trường Đại học Khoa học Tự nhiên (VNU-HUS), **Nhóm 13**.

---

## 1. Thành viên & Phân công nhiệm vụ

| STT | Họ và tên | Mã sinh viên | Phần việc đảm nhiệm |
|---:|---|---|---|
| 1 | **Nông Hồng Sơn** | `23001923` | - Khảo sát và đánh giá chất lượng tập dữ liệu bảng `lung_cancer.csv` (5.000 mẫu, 29 thuộc tính hỗn hợp số – phân loại).<br>- Thực hiện toàn bộ bước **tiền xử lý (Mục 2.1)**: kiểm tra và loại bỏ 26 bản ghi vi phạm logic tuổi (`smoking_years >= age`, `education_years > age - 5`), áp dụng `OneHotEncoder(drop='first')` cho 3 biến đa mức và chuẩn hóa `StandardScaler` / `MinMaxScaler` tạo ma trận 38 chiều.<br>- Triển khai phân tích thống kê, tương quan và **giảm chiều (Mục 2.2)** bằng `PCA` và `TruncatedSVD` (10 cặp thành phần chính 2D, đánh giá phương sai giải thích).<br>- Thực hiện phân cụm `K-Means`, phân loại tuyến tính `Logistic Regression`, hồi quy `Ridge Regression` (Mục 2.4c), tổng hợp [Final_Lung_Cancer_Prediction.ipynb](notebooks/Final_Lung_Cancer_Prediction.ipynb) và rà soát toàn bộ báo cáo. |
| 2 | **Bùi Viết Hải** | `23001867` | - Triển khai và phân tích các **mô hình phân loại đa tiếp cận (Mục 2.4a)**: mô hình sinh `GaussianNB` (mặc định & hiệu chỉnh `var_smoothing=0.1`), mô hình phi tuyến `DecisionTreeClassifier` (khảo sát overfitting và cắt tỉa `max_depth=5`, `min_samples_leaf=10`, `ccp_alpha=0.001`) và `SVC(kernel='rbf')` trên 3 tỷ lệ `4:1`, `7:3`, `6:4` ở không gian 38D gốc và 13D PCA.<br>- Triển khai **phân cụm đối chiếu `GMM (EM)`** ($k = 2..6$), tính các độ đo định lượng (`Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`, `ARI`, `NMI`, `Purity`) và biểu đồ phân biệt đồng thời cụm (màu sắc) – nhãn thực tế (hình dạng).<br>- Đánh giá **tương quan Dự đoán – Thực tế (Mục 2.4b)** (`Confusion Matrix`, `ROC-AUC`, `MCC`, `Cohen's Kappa`, `Pearson r`, `Brier Score`) và thực thi hồi quy phi tuyến `SVR (RBF)`, `RandomForestRegressor` trên hàm quyết định của SVM.<br>- Biên soạn cơ sở lý thuyết, phân tích so sánh thực nghiệm và hoàn thiện báo cáo tiểu luận. |

---

## 2. Tổng quan bài toán & Nguồn dữ liệu

- **Bài toán chính:** Phân loại nhị phân nguy cơ mắc bệnh ung thư phổi (`lung_cancer_risk`: `0` – Nguy cơ thấp, `1` – Nguy cơ cao) và bài toán mở rộng **hồi quy điểm nguy cơ liên tục** dựa trên hàm quyết định của SVM (`decision_function`).
- **Thông tin tập dữ liệu:**
  - **Tên dataset:** *Lung Cancer Prediction Dataset*
  - **Link tải dữ liệu (Kaggle):** https://www.kaggle.com/datasets/dhrubangtalukdar/lung-cancer-prediction-dataset
  - **Quy mô gốc:** **5.000 bản ghi × 30 cột** (29 thuộc tính đầu vào gồm 12 biến số liên tục/đếm, 14 biến nhị phân `{0, 1}` và 3 biến lựa chọn đa mức `1..5`, cùng 1 cột nhãn `lung_cancer_risk`; 0 `NaN`, 0 trùng lặp).
  - **Sau tiền xử lý:** Loại 26 bản ghi phi logic tuổi $\rightarrow$ **4.974 mẫu × 38 đặc trưng** (lớp `0`: 3.744 mẫu – 75,27%; lớp `1`: 1.230 mẫu – 24,73%).

### Hướng dẫn tải và chuẩn bị dữ liệu
Dữ liệu đã được lưu sẵn tại `data/raw/lung_cancer.csv`. Nếu muốn tải lại từ Kaggle:

- **Cách 1 — Tải thủ công từ trình duyệt:**
  1. Truy cập https://www.kaggle.com/datasets/dhrubangtalukdar/lung-cancer-prediction-dataset (đăng nhập tài khoản Kaggle nếu được yêu cầu).
  2. Nhấn **Download** để tải tệp nén `.zip`.
  3. Giải nén tệp `lung_cancer.csv` vào đúng thư mục `data/raw/lung_cancer.csv`.

- **Cách 2 — Tải qua Kaggle CLI:**
  ```powershell
  pip install kaggle
  kaggle datasets download -d dhrubangtalukdar/lung-cancer-prediction-dataset -p data/raw --unzip
  ```

---

## 3. Tổ chức thư mục

```text
VNU-HUS-NongHongSon-Cancer_risk/
├── data/
│   └── raw/
│       └── lung_cancer.csv                 # Tập dữ liệu gốc (5.000 mẫu × 30 cột)
├── notebooks/
│   └── Final_Lung_Cancer_Prediction.ipynb  # Notebook thực thi toàn bộ pipeline 2.1 – 2.4 (RANDOM_STATE = 42)
├── reports/
│   ├── figures/                            # 12 biểu đồ PNG độ phân giải cao xuất tự động từ notebook
│   │   ├── fig01_preprocessing_audit.png
│   │   ├── fig02_correlation_heatmap.png
│   │   ├── fig03a_pca_5comp_pairs.png
│   │   ├── fig03b_svd_5comp_pairs.png
│   │   ├── fig04_explained_variance_compare.png
│   │   ├── fig05_top_dims_vs_target.png
│   │   ├── fig06_clustering_selection.png
│   │   ├── fig07_clustering_color_shape.png
│   │   ├── fig08_classification_overfit_reg.png
│   │   ├── fig09_confusion_matrices.png
│   │   ├── fig10_pred_actual_correlation.png
│   │   └── fig11_regression_comparison.png
│   ├── tables/                             # 13 bảng số liệu CSV định lượng xuất tự động từ notebook
│   │   ├── 01_thong_ke_tho.csv
│   │   ├── 02_kiem_tra_du_lieu_loi.csv
│   │   ├── 03_thong_ke_sau_chuan_hoa_full.csv
│   │   ├── 03_thong_ke_sau_chuan_hoa_top18.csv
│   │   ├── 04_top15_tuong_quan_dau_ra.csv
│   │   ├── 05_thong_ke_5_thanh_phan_pca_svd.csv
│   │   ├── 06_danh_gia_phan_cum_k2_6.csv
│   │   ├── 07_kmeans_k2_crosstab.csv
│   │   ├── 07b_gmm_k2_crosstab.csv
│   │   ├── 08_dac_trung_trung_binh_theo_cum.csv
│   │   ├── 09_ket_qua_phan_loai_toan_bo.csv
│   │   ├── 10_tuong_quan_du_doan_thuc_te.csv
│   │   └── 11_hoi_quy_ham_quyet_dinh_svm.csv
│   ├── Bao_cao.md                          # Báo cáo tiểu luận Markdown
│   ├── Bao_cao.docx                        # Báo cáo tiểu luận bản Word
│   ├── Bao_cao.pdf                         # Báo cáo tiểu luận bản PDF
│   └── Slide_Bao_cao.pptx                  # Slide trình bày tóm tắt (15 trang, 16:9)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 4. Các kịch bản thực nghiệm (Pipeline 2.1 – 2.4)

Toàn bộ thí nghiệm được triển khai khép kín trong `notebooks/Final_Lung_Cancer_Prediction.ipynb` với `RANDOM_STATE = 42` và chống rò rỉ dữ liệu (`ColumnTransformer`, `PCA` và `SVC` sinh nhãn hồi quy chỉ `fit` trên tập Train):

1. **Tiền xử lý & Kiểm định logic:**
   - Kiểm tra `NaN`, trùng lặp, miền sinh lý `oxygen_saturation ∈ [70, 100]` và ràng buộc logic tuổi. Loại **26 bản ghi** (`23` mẫu `smoking_years >= age`, `3` mẫu `education_years > age - 5`); giữ lại `149` mẫu `smoker == 1` có `smoking_years == 0` hoặc `cigarettes_per_day == 0` (mới hút `< 1` đơn vị).
   - Biến đổi `OneHotEncoder(drop='first')` cho 3 biến đa mức (12 biến giả `{0, 1}`), chuẩn hóa `StandardScaler` cho 26 biến số/nhị phân (38 chiều) và chuẩn bị bản `MinMaxScaler [0, 1]` phục vụ `TruncatedSVD`.
   - *Đầu ra:* `01..03*.csv`, `fig01_preprocessing_audit.png`.

2. **Phân tích tương quan & Giảm chiều `PCA` vs `TruncatedSVD`:**
   - Đánh giá tương quan Pearson giữa 29 thuộc tính và `lung_cancer_risk`, trực quan hóa Top 15 biến tương quan mạnh nhất.
   - Rút trích **5 thành phần chính** cho `PCA` (`StandardScaler`) và `TruncatedSVD` (`MinMaxScaler`), vẽ đủ $\binom{5}{2} = 10$ cặp không gian 2D, đối chiếu phương sai giải thích (`43,49%` vs `38,80%`; ngưỡng `≥ 80%` và `≥ 90%` đạt ở 16 và 21 chiều) và phân tích phân bố trên các trục chính (`PC1`, `SVD2`).
   - *Đầu ra:* `04..05*.csv`, `fig02`, `fig03a`, `fig03b`, `fig04`, `fig05`.

3. **Phân cụm không giám sát `K-Means` vs `GMM (EM)`**
   - Ẩn hoàn toàn nhãn đầu ra, khảo sát $k \in \{2, 3, 4, 5, 6\}$ trên không gian 38D chuẩn hóa cho `K-Means` (`k-means++`, `n_init=20`) và `GMM` (`covariance_type='diag'`, `n_init=5`).
   - Chọn $k = 2$ tối ưu qua `Silhouette` (`0,2461`), `Davies-Bouldin` (`1,7403`), `Calinski-Harabasz` (`1.394,82`); đối chiếu nhãn thực qua `ARI` (`0,7840`), `NMI` (`0,6646`), `Purity` (`94,57%`), lập bảng hồ sơ đặc trưng 2 cụm và vẽ biểu đồ Màu sắc (Cụm) – Hình dạng (Nhãn thật).
   - *Đầu ra:* `06..08*.csv`, `fig06_clustering_selection.png`, `fig07_clustering_color_shape.png`.

4. **Phân loại đa mô hình, Đối chứng không gian & Điều chuẩn Overfitting:**
   - Thử nghiệm **4 thuật toán** thuộc **3 nhóm** với **8 cấu hình** (mặc định vs hiệu chỉnh): `GaussianNB` (mặc định vs `var_smoothing=0.1`), `DecisionTreeClassifier` (không giới hạn vs `max_depth=5, min_samples_leaf=10, ccp_alpha=0.001`), `LogisticRegression` (`C=1.0` vs `C=0.1`), `SVC(kernel='rbf')` (`C=1.0` vs `C=0.5`, bọc `CalibratedClassifierCV`).
   - Chạy chéo trên **2 không gian** (`38D gốc` vs `PCA 13D` giữ ~72,4% phương sai) $\times$ **3 tỷ lệ Train:Validation** (`4:1`, `7:3`, `6:4`) = **48 lượt đánh giá**, phân tích `Train − Val Gap` để chẩn đoán overfitting và hiệu quả điều chuẩn.
   - *Đầu ra:* `09_ket_qua_phan_loai_toan_bo.csv`, `fig08_classification_overfit_reg.png`.

5. **Đánh giá tương quan Dự đoán – Thực tế:**
   - Trên tập Validation tỷ lệ chuẩn `4:1` (`N = 995`), đánh giá 4 mô hình đại diện bằng `Confusion Matrix`, `ROC-AUC`, `Pearson r`, `MCC`, `Cohen's Kappa`, `Brier Score` và phân phối xác suất dự đoán $\hat{p}$ theo nhãn thực tế.
   - *Đầu ra:* `10_tuong_quan_du_doan_thuc_te.csv`, `fig09_confusion_matrices.png`, `fig10_pred_actual_correlation.png`.

6. **Chuyển bài toán phân loại về Hồi quy từ hàm quyết định SVM:**
   - Dùng `SVC(kernel='rbf', C=1.0).decision_function` (fit riêng trên Train từng tỷ lệ `4:1`, `7:3`, `6:4`) làm đầu ra liên tục $y_{\text{score}} \in \mathbb{R}$.
   - So sánh **3 mô hình hồi quy** (`Ridge`, `SVR RBF`, `RandomForestRegressor`) giữa **38D nguyên bản** và **PCA 13D (giảm $1/3$ chiều)** qua `RMSE`, `MAE`, $R^2$ và `Pearson r`.
   - *Đầu ra:* `11_hoi_quy_ham_quyet_dinh_svm.csv`, `fig11_regression_comparison.png`.

---

## 5. Cài đặt môi trường & Chạy lại

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab notebooks/Final_Lung_Cancer_Prediction.ipynb
```
