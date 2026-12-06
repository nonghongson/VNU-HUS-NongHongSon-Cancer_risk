<!-- TRANG 1: GIỮ NGUYÊN BÌA THEO FILE WORD MẪU -->
<div align="center">

**ĐẠI HỌC QUỐC GIA HÀ NỘI**  
**TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN**

---

# BÁO CÁO GIỮA KỲ

## Lung Cancer Risk Prediction

**Bộ môn:** Machine Learning  
**Mã lớp học phần:** MAT3533  
**Nhóm thực hiện:** Nhóm 13  
**Số lượng thành viên:** 02  

*Hà Nội, tháng 12 năm 2026*

</div>

---

<!-- TRANG 2: GIỚI THIỆU THÀNH VIÊN -->
## Giới thiệu thành viên

**1. Nông Hồng Sơn – 23001923**
- Tìm hiểu bài toán, khảo sát và đánh giá chất lượng tập dữ liệu bảng `lung_cancer.csv` (5.000 mẫu, 29 thuộc tính đầu vào hỗn hợp số – phân loại).
- Thực hiện toàn bộ bước tiền xử lý dữ liệu (Mục 2.1): kiểm tra và loại bỏ 26 bản ghi vi phạm logic tuổi, chuyển đổi `OneHotEncoder` cho 3 biến lựa chọn đa mức và chuẩn hóa `StandardScaler` / `MinMaxScaler` tạo ma trận đặc trưng 38 chiều.
- Triển khai phân tích thống kê, giảm chiều dữ liệu bằng 02 phương pháp `PCA` và `TruncatedSVD` (Mục 2.2), trực quan hóa 10 cặp thành phần chính và đối chiếu phương sai giải thích.
- Thực hiện mô hình phân loại tuyến tính `Logistic Regression`, mô hình phân cụm `K-Means`, và đánh giá bài toán chuyển đổi hồi quy `Ridge Regression` (Mục 2.4c), đồng thời tổng hợp Jupyter Notebook và rà soát toàn bộ báo cáo.

**2. Bùi Viết Hải – 23001867**
- Triển khai và phân tích các mô hình phân loại đa tiếp cận gồm mô hình sinh `Gaussian Naïve Bayes`, mô hình phi tuyến `Decision Tree` (khảo sát overfitting và hiệu chỉnh `max_depth=5`, `min_samples_leaf=10`, `ccp_alpha=0.001`) và `SVM (RBF)` trên cả 03 tỷ lệ `4:1`, `7:3`, `6:4` ở không gian gốc (38D) và giảm chiều (13D).
- Triển khai đối chiếu phân cụm `GMM (EM)` ($k = 2..6$), tính toán các độ đo định lượng (`Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`, `ARI`, `NMI`, `Purity`) và vẽ biểu đồ phân biệt cụm (màu sắc) – nhãn thực tế (hình dạng).
- Đánh giá tương quan giữa Dự đoán – Thực tế (`Confusion Matrix`, `ROC-AUC`, `MCC`, `Cohen's Kappa`, `Pearson r`, `Brier Score`) và thực thi mô hình hồi quy phi tuyến `SVR (RBF)`, `Random Forest Regressor` trên hàm quyết định của SVM.
- Biên soạn phần cơ sở lý thuyết, phân tích so sánh thực nghiệm và hoàn thiện báo cáo tiểu luận bản mềm.

---

## Mục Lục

- Giới thiệu thành viên và phân công nhiệm vụ
- **Phần 1: Đặt vấn đề và Giới thiệu bài toán**
  - 1.1. Bối cảnh và tính cấp thiết của đề tài
  - 1.2. Mục tiêu nghiên cứu và phạm vi thực hiện
  - 1.3. Quy trình triển khai dự án Học máy
- **Phần 2: Cơ sở lý thuyết các phương pháp**
  - 2.1. Tiền xử lý, mã hóa One-Hot và chuẩn hóa dữ liệu
  - 2.2. Các phương pháp giảm chiều dữ liệu (`PCA` và `TruncatedSVD`)
  - 2.3. Phân cụm không giám sát (`K-Means`, `GMM-EM`) và các độ đo định lượng
  - 2.4. Các phương pháp phân loại có giám sát (Sinh vs Phân biệt; Tuyến tính vs Phi tuyến) và Regularization
  - 2.5. Chuyển đổi bài toán phân loại về hồi quy dựa trên hàm quyết định
- **Phần 3: Tiền xử lý, Phân tích thống kê và Giảm chiều dữ liệu (Mục 2.1 & 2.2)**
  - 3.1. Mô tả cấu trúc dữ liệu và thống kê sơ bộ
  - 3.2. Phát hiện, xử lý dữ liệu lỗi logic và chuẩn hóa (`One-Hot` + `StandardScaler`)
  - 3.3. Phân tích tương quan và giảm chiều bằng `PCA` vs `TruncatedSVD` (5 thành phần chính)
  - 3.4. Đánh giá phương sai giải thích và trực quan hóa mối quan hệ với đầu ra
- **Phần 4: Phân cụm không giám sát dữ liệu (Mục 2.3)**
  - 4.1. Lựa chọn số cụm tối ưu và đánh giá định lượng (`K-Means` vs `GMM`)
  - 4.2. Phân tích cấu trúc cụm, mối quan hệ với đầu ra và trực quan hóa Màu sắc – Hình dạng
- **Phần 5: Phân loại, Đánh giá tương quan và Hồi quy mở rộng (Mục 2.4)**
  - 5.1. So sánh các mô hình phân loại trên tỷ lệ `4:1`, `7:3`, `6:4` (38D gốc vs 13D PCA)
  - 5.2. Phân tích hiện tượng Overfitting và hiệu quả của Regularization
  - 5.3. Trực quan hóa và đánh giá tương quan giữa Dự đoán – Thực tế (Mục 2.4b)
  - 5.4. Chuyển bài toán phân loại về hồi quy từ hàm quyết định `SVM (RBF)` (Mục 2.4c)
- **Phần 6: Kết luận và Hướng phát triển**
- **Tài liệu tham khảo**

---

## Phần 1: Đặt vấn đề và Giới thiệu bài toán

### 1.1. Bối cảnh và tính cấp thiết của đề tài
Ung thư phổi là một trong những bệnh lý ác tính có tỷ lệ tử vong cao nhất trên toàn cầu, phần lớn do bệnh diễn tiến âm thầm ở giai đoạn đầu và thường chỉ được phát hiện khi triệu chứng lâm sàng đã nặng. Việc sàng lọc sớm dựa trên dữ liệu đa chiều — kết hợp thông tin nhân khẩu học, điều kiện kinh tế – tiếp cận y tế, tiền sử hút thuốc (số năm hút, số điếu/ngày, chỉ số `pack_years`), phơi nhiễm môi trường (`air_pollution_index`, `radon_exposure`, `occupational_exposure`), bệnh nền hô hấp (`copd`, `asthma`, `previous_tb`), triệu chứng cơ năng và các chỉ số cận lâm sàng (`fev1_x10`, `oxygen_saturation`, `crp_level`, `xray_abnormal`) — có ý nghĩa thực tiễn rất lớn trong phân tầng nguy cơ trước khi chỉ định chụp cắt lớp vi tính liều thấp (LDCT) hoặc sinh thiết xâm lấn.

Trong Học máy ứng dụng y tế, một quy trình đáng tin cậy không dừng lại ở việc huấn luyện một mô hình đạt độ chính xác cao, mà cần giải quyết đồng bộ nhiều bài toán: làm sạch các bản ghi phi logic phát sinh trong thu thập, mã hóa hợp lý các thuộc tính hỗn hợp số – phân loại, khám phá cấu trúc tiềm ẩn không nhãn qua giảm chiều và phân cụm, kiểm soát hiện tượng quá khớp (overfitting) giữa các tỷ lệ chia tập dữ liệu, đánh giá tương quan giữa xác suất dự đoán với thực tế lâm sàng, cũng như mở rộng sang bài toán hồi quy điểm nguy cơ liên tục phục vụ xếp hạng ưu tiên bệnh nhân.

### 1.2. Mục tiêu nghiên cứu và phạm vi thực hiện
Đề tài sử dụng tập dữ liệu mới `data/raw/lung_cancer.csv` gồm **5.000 mẫu bệnh nhân** và **29 thuộc tính đầu vào** (đáp ứng yêu cầu tối thiểu 15 thuộc tính hỗn hợp số – phân loại và tối thiểu 300 mẫu) cùng biến đầu ra phân loại nhị phân `lung_cancer_risk` (`0`: Nguy cơ thấp, `1`: Nguy cơ cao). Các mục tiêu cụ thể bao gồm:
1. **Tiền xử lý toàn diện (Mục 2.1):** Khảo sát cấu trúc, kiểm định và loại bỏ bản ghi lỗi logic tuổi, chuyển đổi các biến lựa chọn đa mức sang `One-Hot Encoding`, chuẩn hóa `StandardScaler` / `MinMaxScaler` thành không gian 38 đặc trưng sạch.
2. **Phân tích và giảm chiều dữ liệu (Mục 2.2):** Áp dụng và đối chiếu **02 phương pháp giảm chiều khác nhau** (`PCA` và `TruncatedSVD`), phân tích tham số thống kê cho 5 thành phần chính, trực quan hóa 10 cặp thành phần 2D, định lượng phương sai giải thích (explained variance) và đánh giá khả năng tách lớp.
3. **Phân cụm không giám sát (Mục 2.3):** Thực hiện `K-Means` và đối chiếu `GMM (EM)` khi bỏ nhãn đầu ra, chọn $k$ tối ưu, đánh giá định lượng (`Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`, `ARI`, `NMI`, `Purity`) và trực quan hóa đồng thời cụm (màu sắc) và nhãn thực tế (hình dạng).
4. **Phân loại đa mô hình & chuyển đổi hồi quy (Mục 2.4):**
   - Thử nghiệm 04 mô hình phân loại từ 03 nhóm (`GaussianNB`, `Decision Tree`, `Logistic Regression`, `SVM-RBF`) trên 03 tỷ lệ `4:1`, `7:3`, `6:4`, đối chứng giữa 38D gốc và 13D PCA, phân tích overfitting và áp dụng điều chuẩn (regularization).
   - Trực quan hóa và đánh giá tương quan Dự đoán – Thực tế (`Confusion Matrix`, `ROC-AUC`, `MCC`, `Cohen's Kappa`, `Pearson r`, `Brier Score`).
   - Chuyển bài toán về dạng hồi quy dựa trên giá trị hàm quyết định `SVC(kernel='rbf').decision_function`, đối chiếu `Ridge Regression`, `SVR (RBF)` và `Random Forest Regressor` trên 38D nguyên bản và 13D giảm $1/3$ chiều.

### 1.3. Quy trình triển khai dự án Học máy
Dự án tuân thủ chặt chẽ quy trình chuẩn CRISP-DM gồm 6 bước được tự động hóa hoàn toàn trong `notebooks/Final_Lung_Cancer_Prediction.ipynb`:
1. **Xác định vấn đề:** Chuyển hóa nhu cầu sàng lọc nguy cơ ung thư phổi thành bài toán phân loại nhị phân, phân cụm khám phá và hồi quy điểm nguy cơ liên tục.
2. **Thu thập & Khảo sát dữ liệu:** Nạp `data/raw/lung_cancer.csv`, kiểm tra kiểu biến, phân bố lớp và thống kê mô tả 29 thuộc tính.
3. **Tiền xử lý & Biến đổi đặc trưng:** Kiểm tra lỗi logic (`smoking_years >= age`, `education_years > age - 5`), áp dụng `OneHotEncoder(drop='first')` và `StandardScaler` trong từng bước chia tách Train/Validation để loại bỏ rò rỉ dữ liệu.
4. **Phân tích giảm chiều & Phân cụm:** Chiếu dữ liệu qua `PCA` và `TruncatedSVD` (5 thành phần), phân cụm `K-Means` và `GMM` ($k = 2..6$).
5. **Mô hình hóa có giám sát & Hiệu chỉnh:** Huấn luyện các mô hình phân loại (Mục 2.4a) và hồi quy trên hàm quyết định (Mục 2.4c) qua các kịch bản chia tỷ lệ và số chiều khác nhau.
6. **Đánh giá & So sánh:** Tổng hợp 13 bảng CSV định lượng (`reports/tables/`) và 12 biểu đồ (`reports/figures/`) để phân tích ưu/nhược điểm và đề xuất hướng cải tiến.

---

## Phần 2: Cơ sở lý thuyết các phương pháp

### 2.1. Tiền xử lý, mã hóa One-Hot và chuẩn hóa dữ liệu
- **Mã hóa One-Hot (`OneHotEncoder`):** Với thuộc tính lựa chọn rời rạc có $C$ mức (ví dụ `income_level`, `diet_quality`, `healthcare_access` với $C=5$ mức từ `Rat_thap` đến `Rat_cao`), việc giữ nguyên giá trị số `1..5` áp đặt giả định khoảng cách tuyến tính đều nhau giữa các mức. One-Hot Encoding chuyển mỗi biến thành $(C-1)$ biến giả nhị phân $\{0, 1\}$ (với `drop='first'`), giúp loại bỏ giả định khoảng cách tuyến tính đồng thời tránh hiện tượng đa cộng tuyến hoàn hảo (dummy variable trap) trong các mô hình tuyến tính.
- **Chuẩn hóa Z-score (`StandardScaler`):** Biến đổi từng đặc trưng theo công thức $x' = \frac{x - \mu}{\sigma}$ để đạt trung bình $0$ và độ lệch chuẩn $1$. Bước này bắt buộc đối với `PCA`, `K-Means`, `GMM`, `Logistic Regression`, `Ridge` và `SVM/SVR` vì các thuật toán dựa trên khoảng cách Euclid hoặc tổng bình phương trọng số rất nhạy cảm với sự chênh lệch thang đo giữa các biến (ví dụ `air_pollution_index` $\in [20, 130]$ so với biến nhị phân $\in \{0, 1\}$).
- **Chuẩn hóa Min-Max (`MinMaxScaler`):** Biến đổi về đoạn $[0, 1]$ theo $x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$, bảo toàn tính không âm của ma trận đặc trưng để phục vụ phân rã `TruncatedSVD` không tâm hóa.

### 2.2. Các phương pháp giảm chiều dữ liệu (`PCA` và `TruncatedSVD`)
- **Phân tích thành phần chính (`PCA`):** Là phép biến đổi tuyến tính trực giao đưa ma trận dữ liệu đã tâm hóa $\mathbf{X} \in \mathbb{R}^{n \times d}$ sang hệ tọa độ mới $\mathbf{Z} = \mathbf{X}\mathbf{W}$ sao cho phương sai trên từng trục trực giao giảm dần. Các vector cơ sở $\mathbf{w}_j$ là vector riêng của ma trận hiệp phương sai $\mathbf{\Sigma} = \frac{1}{n-1}\mathbf{X}^\top \mathbf{X}$ ứng với trị riêng $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d$. Tỷ lệ phương sai giải thích của thành phần thứ $j$ là $\text{EVR}_j = \frac{\lambda_j}{\sum_{m=1}^d \lambda_m}$.
- **Phân rã giá trị kỳ dị cắt cụt (`TruncatedSVD`):** Khác với PCA (luôn trừ giá trị trung bình từng cột trước khi phân rã), `TruncatedSVD` phân tích trực tiếp ma trận $\mathbf{X}$ (ở đây là ma trận không âm sau `MinMaxScaler`) thành $\mathbf{X} \approx \mathbf{U}_k \mathbf{\Sigma}_k \mathbf{V}_k^\top$. Khi dữ liệu không tâm hóa và toàn giá trị không âm, thành phần kỳ dị thứ nhất (`SVD1`) thường phản ánh hướng trung bình tổng thể (mean-offset direction), còn các thành phần tiếp theo (`SVD2..SVDk`) mới nắm bắt biến thiên phân biệt giữa các nhóm dữ liệu.

### 2.3. Phân cụm không giám sát (`K-Means`, `GMM-EM`) và các độ đo định lượng
- **K-Means (`k-means++`):** Phân hoạch $n$ mẫu vào $k$ cụm rời nhau $\{C_1, \dots, C_k\}$ nhằm tối thiểu hóa tổng bình phương khoảng cách nội cụm (Inertia / WCSS):
  $$\min_{\{C_j\}_{j=1}^k} \sum_{j=1}^k \sum_{\mathbf{x}_i \in C_j} \|\mathbf{x}_i - \boldsymbol{\mu}_j\|_2^2$$
- **Gaussian Mixture Model (`GMM` – Thuật toán EM):** Mô hình hóa mật độ dữ liệu như tổ hợp lồi của $k$ phân phối chuẩn đa biến $p(\mathbf{x}) = \sum_{j=1}^k \pi_j \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_j, \mathbf{\Sigma}_j)$ và ước lượng tham số qua 2 bước lặp Expectation (tính xác suất hậu nghiệm thuộc cụm) và Maximization (cập nhật $\pi_j, \boldsymbol{\mu}_j, \mathbf{\Sigma}_j$). Khác với K-Means gán cứng (hard clustering) theo biên cầu, GMM thực hiện gán mềm (soft clustering) linh hoạt theo hình dạng phương sai từng chiều.
- **Độ đo định lượng:**
  - *Nội tại (không dùng nhãn):* **Silhouette Score** $\in [-1, 1]$ (càng gần $1$ cụm càng tách biệt), **Davies-Bouldin Index** (càng nhỏ càng tốt), **Calinski-Harabasz Index** (càng lớn càng tốt).
  - *Đối chiếu với đầu ra thực tế:* **Adjusted Rand Index (ARI)** $\in [-1, 1]$ hiệu chỉnh theo ngẫu nhiên, **Normalized Mutual Information (NMI)** $\in [0, 1]$, **V-Measure** và **Purity** (tỷ lệ mẫu thuộc nhãn đa số trong mỗi cụm).

### 2.4. Các phương pháp phân loại có giám sát và Regularization
Bốn mô hình được lựa chọn bao phủ đầy đủ 03 nhóm phương pháp, cả tiếp cận **Sinh (Generative)** lẫn **Phân biệt (Discriminative)**, cả **Tuyến tính** lẫn **Phi tuyến**:
1. **Gaussian Naïve Bayes (Nhóm 1 — Mô hình Sinh):** Ước lượng phân phối đồng thời thông qua định lý Bayes $P(y \mid \mathbf{x}) \propto P(y) \prod_{j=1}^d P(x_j \mid y)$ với giả định độc lập có điều kiện giữa các đặc trưng và mỗi $x_j \mid y \sim \mathcal{N}(\mu_{y,j}, \sigma_{y,j}^2)$.
2. **Decision Tree (Nhóm 1 — Phi tuyến):** Phân hoạch đệ quy không gian đặc trưng theo ngưỡng tối thiểu hóa độ bất thuần Gini $G = 1 - \sum_c p_c^2$. Cây không giới hạn độ sâu dễ ghi nhớ nhiễu (overfitting); các biện pháp hiệu chỉnh (regularization) gồm giới hạn độ sâu `max_depth`, số mẫu tối thiểu tại lá `min_samples_leaf` và cắt tỉa phức tạp `ccp_alpha`.
3. **Logistic Regression (Nhóm 2 — Phân biệt, Tuyến tính):** Mô hình hóa log-odds tuyến tính $P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}$ kết hợp phạt điều chuẩn $L_2$: $\mathcal{L}(\mathbf{w}) + \frac{1}{2C}\|\mathbf{w}\|_2^2$ (tham số $C$ càng nhỏ thì điều chuẩn càng mạnh).
4. **Support Vector Machine với Kernel RBF (Nhóm 3 — Phân biệt, Phi tuyến):** Tìm siêu phẳng có lề cực đại trong không gian đặc trưng ẩn cảm sinh bởi nhân xuyên tâm $K(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|_2^2)$, điều tiết đánh đổi sai số – độ trơn biên thông qua tham số phạt $C$.

Để đánh giá **tương quan Dự đoán – Thực tế** (Mục 2.4b), ngoài `Accuracy`, `F1-Score`, `ROC-AUC`, báo cáo sử dụng **Matthews Correlation Coefficient (MCC)** $\in [-1, 1]$ (đáng tin cậy khi dữ liệu lệch lớp), **Cohen's Kappa ($\kappa$)**, **Pearson $r$** (tương quan giữa xác suất dự đoán $\hat{p}$ và nhãn $y$), và **Brier Score** $= \frac{1}{n}\sum (\hat{p}_i - y_i)^2$ (đo độ chuẩn xác xác suất).

### 2.5. Chuyển đổi bài toán phân loại về hồi quy dựa trên hàm quyết định
Với mô hình phân loại `SVC(kernel='rbf')`, hàm quyết định có dạng:
$$f(\mathbf{x}) = \sum_{i \in SV} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b$$
Giá trị thực $y_{\text{score}}(\mathbf{x}) = f(\mathbf{x}) \in \mathbb{R}$ biểu thị khoảng cách có dấu tới siêu phẳng phân tách (dương nghiêng về nguy cơ cao, âm nghiêng về nguy cơ thấp, độ lớn thể hiện mức độ tự tin). Khi đặt $y_{\text{score}}$ làm biến mục tiêu liên tục, bài toán trở thành **hồi quy xấp xỉ hàm điểm nguy cơ** được giải quyết bằng 03 mô hình: **Ridge Regression** (tuyến tính có phạt $L_2$), **SVR (RBF)** (hồi quy kernel phi tuyến dùng $\varepsilon$-insensitive loss), và **Random Forest Regressor** (trung bình tập hợp cây hồi quy phi tuyến), đánh giá qua `RMSE`, `MAE`, $R^2$ và `Pearson r`.

---

## Phần 3: Tiền xử lý, Phân tích thống kê và Giảm chiều dữ liệu (Mục 2.1 & 2.2)

### 3.1. Mô tả cấu trúc dữ liệu và thống kê sơ bộ
Tập dữ liệu gốc `data/raw/lung_cancer.csv` gồm **5.000 bản ghi** và **30 cột** (29 thuộc tính đầu vào và 1 biến mục tiêu nhị phân `lung_cancer_risk`), hoàn toàn không có giá trị bị thiếu (`NaN = 0`) và không có bản ghi trùng lặp (`Duplicates = 0`). Phân bố nhãn ban đầu gồm **3.756 mẫu lớp `0` (Nguy cơ thấp, 75,12%)** và **1.244 mẫu lớp `1` (Nguy cơ cao, 24,88%)** — phản ánh tỷ lệ mất cân bằng tự nhiên ~3:1 trong dữ liệu sàng lọc cộng đồng.

Về bản chất dữ liệu, 29 thuộc tính đầu vào gồm đầy đủ cả biến số và biến phân loại lựa chọn:
- **12 biến số liên tục/đếm:** `age` (18–90), `education_years` (5–20), `smoking_years` (0–52), `cigarettes_per_day` (0–44), `pack_years` (0–60), `air_pollution_index` (20–130), `bmi` (16–37), `oxygen_saturation` (85–100), `fev1_x10` (5–37), `crp_level` (0–33), `exercise_hours_per_week` (0–10), `alcohol_units_per_week` (0–23).
- **14 biến lựa chọn nhị phân `{0, 1}`:** `gender`, `smoker`, `passive_smoking`, `occupational_exposure`, `radon_exposure`, `family_history_cancer`, `copd`, `asthma`, `previous_tb`, `chronic_cough`, `chest_pain`, `shortness_of_breath`, `fatigue`, `xray_abnormal`.
- **03 biến lựa chọn đa mức `{1, 2, 3, 4, 5}`:** `income_level`, `diet_quality`, `healthcare_access` (biểu thị 5 mức phân loại từ `Rất thấp` đến `Rất cao`).

Bảng dưới đây trích dẫn thống kê sơ bộ các thuộc tính tiêu biểu trên 5.000 bản ghi thô (toàn bộ 30 biến được lưu tại `reports/tables/01_thong_ke_tho.csv`):

| Thuộc tính | Mean | Std | Min | Median (50%) | Max | Skewness | Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|
| `age` | 54,566 | 11,933 | 18 | 55 | 90 | -0,032 | -0,039 |
| `smoking_years` | 8,822 | 11,652 | 0 | 0 | 52 | 0,996 | -0,246 |
| `cigarettes_per_day` | 6,686 | 9,033 | 0 | 0 | 44 | 1,064 | -0,042 |
| `pack_years` | 6,249 | 9,965 | 0 | 0 | 60 | 1,811 | 3,125 |
| `air_pollution_index` | 64,279 | 19,480 | 20 | 64 | 130 | 0,049 | -0,232 |
| `oxygen_saturation` | 96,089 | 3,412 | 85 | 97 | 100 | -1,257 | 1,303 |
| `fev1_x10` | 31,476 | 5,214 | 5 | 33 | 37 | -1,604 | 2,841 |
| `crp_level` | 4,594 | 5,334 | 0 | 3 | 33 | 1,591 | 2,584 |
| `bmi` | 23,605 | 3,937 | 16 | 24 | 37 | 0,153 | -0,288 |
| `xray_abnormal` | 0,201 | 0,401 | 0 | 0 | 1 | 1,490 | 0,219 |

Quan sát độ lệch (Skewness) cho thấy các chỉ số bệnh lý và phơi nhiễm nặng như `pack_years` (`+1,811`), `crp_level` (`+1,591`) lệch phải rõ rệt (tập trung ở mức thấp và kéo đuôi dài về phía ca bệnh nặng), trong khi các chỉ số chức năng hô hấp như `fev1_x10` (`-1,604`) và `oxygen_saturation` (`-1,257`) lệch trái mạnh (đa số bình thường và tụt sâu ở nhóm nguy cơ cao).

### 3.2. Phát hiện, xử lý dữ liệu lỗi logic và chuẩn hóa
Mặc dù không có giá trị `NaN` hay trùng lặp, quá trình kiểm tra ràng buộc miền giá trị và logic lâm sàng phát hiện các trường hợp bất thường sau:

| Quy tắc kiểm tra | Số bản ghi phát hiện | Hướng xử lý áp dụng |
|---|---:|---|
| Giá trị khuyết thiếu (`NaN`) / Trùng lặp hoàn toàn | 0 / 0 | Không cần điền khuyết hay xóa trùng |
| `smoking_years >= age` (số năm hút $\ge$ tuổi đời, vd: 18 tuổi hút 25 năm) | **23** | Loại bỏ khỏi tập dữ liệu sạch |
| `education_years > age - 5` (số năm đi học vượt ngưỡng tuổi bắt đầu học) | **3** | Loại bỏ khỏi tập dữ liệu sạch |
| Giá trị âm hoặc `oxygen_saturation` ngoài biên sinh lý `[70, 100]` | 0 | Không vi phạm |
| `smoker == 1` nhưng `smoking_years == 0` hoặc `cigarettes_per_day == 0` | 149 | Giữ lại (biểu thị mức hút < 1 năm / < 1 điếu làm tròn `0`, nhất quán với `pack_years = 0`) |

Sau khi loại bỏ **26 bản ghi phi logic** (chiếm 0,52%), tập dữ liệu sạch còn **4.974 mẫu** với phân bố nhãn ổn định: **3.744 mẫu lớp `0` (75,27%)** và **1.230 mẫu lớp `1` (24,73%)**.

Tiếp theo, dữ liệu được chuyển đổi và chuẩn hóa thông qua `ColumnTransformer`:
1. Ánh xạ 3 biến lựa chọn đa mức (`income_level`, `diet_quality`, `healthcare_access`) sang nhãn phân loại (`Rat_thap`, `Thap`, `Trung_binh`, `Cao`, `Rat_cao`) và áp dụng **`OneHotEncoder(drop='first')`**, tạo ra **12 biến giả nhị phân** (ví dụ `income_level_Thap`, `income_level_Trung_binh`, `income_level_Cao`, `income_level_Rat_cao`).
2. Áp dụng **`StandardScaler`** cho 12 biến số và 14 biến nhị phân (đưa về $\mu = 0,0000$, $\sigma = 1,0001$), đồng thời chuẩn bị phiên bản `MinMaxScaler [0, 1]` phục vụ `TruncatedSVD`.

**Mô tả dữ liệu sau chuẩn hóa:** Ma trận đầu vào sau tiền xử lý có kích thước **4.974 mẫu × 38 đặc trưng** (12 biến số Z-score + 14 biến nhị phân Z-score + 12 biến One-Hot `{0, 1}`), hoàn toàn sạch lỗi logic và đồng nhất thang đo. Toàn bộ quá trình biến đổi trong mục phân loại/hồi quy (2.4) đều được `fit` riêng trên tập Train để đảm bảo không rò rỉ dữ liệu.

![Kiểm chứng tiền xử lý và chuẩn hóa dữ liệu](figures/fig01_preprocessing_audit.png)

*Hình 1: Phân bố nhãn sau làm sạch (trái) và thang đo các biến số tiêu biểu trước (giữa) và sau khi chuẩn hóa `StandardScaler` (phải).*

### 3.3. Phân tích tương quan và giảm chiều bằng `PCA` vs `TruncatedSVD`
Phân tích tương quan Pearson trên 4.974 mẫu sạch cho thấy nhóm biến liên quan trực tiếp đến tiền sử hút thuốc và suy giảm hô hấp có liên hệ mạnh nhất với `lung_cancer_risk`: `pack_years` ($r = +0,830$), `fev1_x10` ($r = -0,786$), `crp_level` ($r = +0,779$), `oxygen_saturation` ($r = -0,765$), `cigarettes_per_day` ($r = +0,750$), `xray_abnormal` ($r = +0,747$), `smoking_years` ($r = +0,726$), `shortness_of_breath` ($r = +0,656$), `smoker` ($r = +0,630$), `chronic_cough` ($r = +0,627$) và `copd` ($r = +0,615$). Ngược lại, các yếu tố kinh tế – lối sống (`income_level`, `diet_quality`, `healthcare_access`, `bmi`) chỉ có tương quan tuyến tính đơn biến rất yếu ($|r| < 0,05$).

![Ma trận tương quan Pearson và xếp hạng tương quan với đầu ra](figures/fig02_correlation_heatmap.png)

*Hình 2: Ma trận tương quan giữa 12 đặc trưng nổi bật (trái) và xếp hạng Top 15 biến có tương quan mạnh nhất với `lung_cancer_risk` (phải).*

Tiếp theo, nhóm áp dụng **02 phương pháp giảm chiều dữ liệu** trên không gian 38 đặc trưng với **5 thành phần chính**:
- **Phương pháp 1 (`PCA` trên `StandardScaler + OHE`):** Bảo tồn **43,49%** tổng phương sai ở 5 thành phần đầu tiên; trong đó riêng `PC1` chiếm tới **28,20%** phương sai và có tương quan rất mạnh với đầu ra ($r = +0,8564$), còn `PC2..PC5` mỗi trục giải thích khoảng `3,75% – 3,88%`. Để bảo tồn $\ge 80\%$ và $\ge 90\%$ phương sai, `PCA` cần lần lượt **16** và **21** thành phần.
- **Phương pháp 2 (`TruncatedSVD` trên `MinMaxScaler [0,1] + OHE`):** Do phân rã trên ma trận không âm chưa tâm hóa, thành phần `SVD1` nắm giữ hướng giá trị trung bình tổng thể (tỷ lệ *phương sai quanh tâm* chỉ `1,96%`, `Mean = 2,0067`), trong khi **`SVD2`** mới là trục phân biệt nguy cơ chính (**14,48%** phương sai, tương quan $r = +0,8411$ với đầu ra). Tổng 5 thành phần `SVD1..SVD5` bảo tồn **38,80%** phương sai.

| Thành phần | Mean | Std | Min | Median | Max | Skew | Explained Var | Var Ratio (%) | Tích lũy (%) | Corr với `y` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PC1` | 0,000 | 2,799 | -2,500 | -1,702 | 10,456 | 1,285 | 7,834 | 28,20% | 28,20% | **+0,8564** |
| `PC2` | 0,000 | 1,038 | -3,445 | -0,087 | 4,131 | 0,383 | 1,077 | 3,88% | 32,07% | +0,0492 |
| `PC3` | 0,000 | 1,035 | -4,048 | -0,004 | 3,596 | -0,058 | 1,071 | 3,85% | 35,93% | -0,0065 |
| `PC4` | 0,000 | 1,029 | -3,514 | -0,015 | 3,534 | 0,132 | 1,059 | 3,81% | 39,74% | +0,0157 |
| `PC5` | 0,000 | 1,021 | -3,097 | -0,046 | 4,234 | 0,228 | 1,043 | 3,75% | **43,49%** | +0,0518 |
| `SVD1` | 2,007 | 0,302 | 1,083 | 2,000 | 2,982 | 0,072 | 0,091 | 1,96% | 1,96% | +0,3978 |
| `SVD2` | -0,050 | 0,819 | -0,897 | -0,585 | 2,308 | 1,020 | 0,670 | 14,48% | 16,44% | **+0,8411** |
| `SVD3` | 0,001 | 0,593 | -1,297 | 0,019 | 1,290 | 0,002 | 0,351 | 7,59% | 24,03% | -0,0125 |
| `SVD4` | 0,001 | 0,587 | -1,125 | 0,024 | 1,084 | -0,015 | 0,345 | 7,45% | 31,48% | -0,0171 |
| `SVD5` | -0,001 | 0,582 | -1,218 | 0,021 | 1,190 | 0,017 | 0,339 | 7,32% | **38,80%** | +0,0034 |

![So sánh Scree Plot và phương sai giải thích tích lũy PCA vs TruncatedSVD](figures/fig04_explained_variance_compare.png)

*Hình 3: Scree Plot (trái) và đường cong phương sai giải thích tích lũy (phải) giữa `PCA` và `TruncatedSVD`.*

### 3.4. Trực quan hóa 10 cặp thành phần chính và so sánh hai phương pháp
Hình 4a và 4b hiển thị đồng thời toàn bộ $\binom{5}{2} = 10$ cặp không gian 2D từ 5 thành phần chính của cả `PCA` và `TruncatedSVD`:

![Trực quan hóa 10 cặp thành phần chính PCA](figures/fig03a_pca_5comp_pairs.png)

*Hình 4a: Ma trận trực quan hóa 10 cặp thành phần chính `PC1..PC5` của `PCA` (StandardScaler).*

![Trực quan hóa 10 cặp thành phần chính TruncatedSVD](figures/fig03b_svd_5comp_pairs.png)

*Hình 4b: Ma trận trực quan hóa 10 cặp thành phần chính `SVD1..SVD5` của `TruncatedSVD` (MinMaxScaler).*

![Mối quan hệ các chiều chính với nhãn đầu ra](figures/fig05_top_dims_vs_target.png)

*Hình 5: Biểu đồ Violin/Boxplot thể hiện sự tách biệt phân phối theo nhãn `lung_cancer_risk` trên `PC1`, `SVD2` và 4 biến gốc quan trọng nhất.*

**So sánh và đánh giá hai phương pháp giảm chiều:**
1. **Khả năng cô đọng phương sai:** `PCA` trên dữ liệu chuẩn hóa Z-score cô đọng thông tin hiệu quả hơn ở thành phần đầu tiên (`PC1 = 28,20%`, tổng 5 thành phần = `43,49%`) so với `TruncatedSVD` (`38,80%`), vì phép tâm hóa của PCA loại bỏ dịch chuyển trung bình và dồn toàn bộ trục biến thiên lớn nhất (nguy cơ bệnh lý) vào `PC1`.
2. **Cấu trúc phân tách lớp trên 10 cặp thành phần:** Trong `PCA`, mọi cặp chứa `PC1` (`PC1–PC2`, `PC1–PC3`, `PC1–PC4`, `PC1–PC5`) đều tách biệt rất rõ ràng nhóm `Nguy cơ thấp (0)` (tập trung ở vùng $PC1 < 1$) và `Nguy cơ cao (1)` (trải rộng ở $PC1 > 1$), còn các cặp `PC2..PC5` giao thoa hình cầu đồng tâm vì chủ yếu chứa biến thiên nhân khẩu học/kinh tế độc lập. Trong `TruncatedSVD`, trục phân tách chuyển sang **`SVD2`** (và cặp `SVD1–SVD2` tạo biên phân tách hơi chéo vì `SVD1` mang một phần tương quan $+0,398$ với đầu ra).
3. **Tính tương thích với mô hình hạ nguồn:** `PCA` cho các thành phần trực giao hoàn toàn với phương sai chuẩn hóa đồng nhất, đặc biệt phù hợp làm tiền xử lý cho phân cụm `K-Means` và mô hình sinh `GaussianNB`.

---

## Phần 4: Phân cụm không giám sát dữ liệu (Mục 2.3)

### 4.1. Lựa chọn số cụm tối ưu và đánh giá định lượng
Sau khi loại bỏ hoàn toàn nhãn `lung_cancer_risk`, hai thuật toán **K-Means** (`k-means++`, `n_init=20`) và **GMM (EM)** (`covariance_type='diag'`, `n_init=5`) được khảo sát với $k \in \{2, 3, 4, 5, 6\}$ trên không gian 38 đặc trưng đã chuẩn hóa:

| Thuật toán | $k$ | Inertia / BIC | Silhouette ($\uparrow$) | Davies-Bouldin ($\downarrow$) | Calinski-Harabasz ($\uparrow$) | ARI ($\uparrow$) | NMI ($\uparrow$) | Purity ($\uparrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **K-Means** | **2** | 107.891,1 | **0,2461** | **1,7403** | **1.394,82** | **0,7840** | **0,6646** | **0,9457** |
| K-Means | 3 | 101.235,7 | 0,1321 | 2,5447 | 906,51 | 0,4710 | 0,4970 | 0,9176 |
| K-Means | 4 | 97.954,6 | 0,1312 | 2,4560 | 679,95 | 0,3829 | 0,4263 | 0,9180 |
| K-Means | 5 | 95.237,5 | 0,0761 | 2,7416 | 559,85 | 0,2449 | 0,3813 | 0,9063 |
| K-Means | 6 | 93.088,0 | 0,0722 | 2,7724 | 481,07 | 0,1917 | 0,3530 | 0,8884 |
| **GMM (EM)** | **2** | 152.508,7 | **0,2230** | **1,8570** | **1.345,57** | **0,6327** | **0,5653** | **0,9007** |
| GMM (EM) | 3 | -1.389,5 | 0,1375 | 3,2959 | 588,60 | 0,3534 | 0,3654 | 0,7947 |
| GMM (EM) | 4 | -52.717,9 | 0,0787 | 3,4889 | 457,64 | 0,2796 | 0,3214 | 0,8040 |

![Lựa chọn số cụm tối ưu k=2..6 cho K-Means và GMM](figures/fig06_clustering_selection.png)

*Hình 6: Khảo sát Inertia (trái), Silhouette Score (giữa) và độ đồng thuận ARI/NMI với nhãn thực tế (phải) theo $k = 2..6$.*

**Nhận xét lựa chọn $k$ và so sánh định lượng:**
- Tại **$k = 2$**, cả K-Means và GMM đều đạt đỉnh tuyệt đối trên tất cả chỉ số cấu trúc nội tại: `K-Means` đạt **Silhouette = 0,2461**, **Davies-Bouldin = 1,7403** (thấp nhất) và **Calinski-Harabasz = 1.394,82** (cao nhất). Khi tăng $k \ge 3$, `Silhouette` sụt giảm gần một nửa (xuống `0,1321` ở $k=3$). Điều này chứng minh cấu trúc hình học tự nhiên của dữ liệu gồm **2 cụm chính tách biệt rõ ràng**.
- Dù không hề nhìn thấy nhãn đầu ra, **K-Means ($k=2$)** phục hồi lại nhãn `lung_cancer_risk` với độ đồng thuận rất cao: **`ARI = 0,7840`**, **`NMI = 0,6646`**, và độ tinh khiết cụm **`Purity = 94,57%`** — vượt trội hơn `GMM (EM)` (`ARI = 0,6327`, `NMI = 0,5653`, `Purity = 90,07%`) do hiệp phương sai đường chéo của GMM gán quá rộng vùng chuyển tiếp vào cụm nguy cơ cao (482 mẫu nhãn `0` rơi vào Cụm 1 so với chỉ 218 mẫu ở K-Means).

### 4.2. Phân tích quan hệ đầu vào – đầu ra trong các cụm và trực quan hóa
Đối chiếu bảng chéo và hồ sơ trung bình đặc trưng đầu vào giữa 2 cụm của `K-Means (k=2)`:

| Thuộc tính / Chỉ số | Cụm 0 ($n = 3.578$) | Cụm 1 ($n = 1.396$) | Chênh lệch (Cụm 1 − Cụm 0) |
|---|---:|---:|---:|
| **Nhãn thực `0` / `1` (K-Means)** | **3.526** / 52 | 218 / **1.178** | Tỷ lệ `lung_cancer_risk=1`: **84,4%** vs **1,5%** |
| `pack_years` (trung bình) | 0,995 | **19,498** | +18,503 |
| `smoking_years` | 3,244 | **22,683** | +19,439 |
| `cigarettes_per_day` | 2,198 | **18,122** | +15,924 |
| `crp_level` (chỉ số viêm CRP) | 1,960 | **11,233** | +9,272 |
| `fev1_x10` (chức năng thông khí) | **34,068** | 24,944 | -9,124 |
| `oxygen_saturation` ($SpO_2$) | **97,756** | 91,881 | -5,875 |
| `xray_abnormal` (tỷ lệ bất thường X-quang) | 0,018 (1,8%) | **0,663** (66,3%) | +0,644 |
| `copd` (tỷ lệ bệnh phổi tắc nghẽn) | 0,017 (1,7%) | **0,519** (51,9%) | +0,501 |

**Phân tích mối quan hệ:** Các mẫu thuộc **Cụm 0** đại diện cho nhóm bệnh nhân khỏe mạnh / ít phơi nhiễm thuốc lá (`pack_years` trung bình `< 1`, `fev1_x10 ≈ 34,1`, `SpO2 ≈ 97,8%`), dẫn tới chỉ có **1,5%** (52/3.578 ca) mang nhãn nguy cơ cao. Ngược lại, **Cụm 1** quy tụ nhóm có tiền sử hút thuốc nặng (`pack_years ≈ 19,5`, trung bình ~22,7 năm hút), viêm hệ thống tăng vọt (`crp_level ≈ 11,2`), suy giảm thông khí (`fev1_x10 ≈ 24,9`), tỷ lệ bất thường X-quang `66,3%` và COPD `51,9%`, kéo theo **84,4%** mẫu (1.178/1.396 ca) thuộc nhãn nguy cơ cao `1`.

![Trực quan hóa phân cụm phân biệt đồng thời Màu sắc (Cụm) và Hình dạng (Nhãn thực tế)](figures/fig07_clustering_color_shape.png)

*Hình 7: Trực quan hóa không gian `(PC1, PC2)` đánh dấu đồng thời **Cụm dự đoán qua màu sắc** (Xanh: Cụm 0, Đỏ: Cụm 1) và **Nhãn thực tế qua hình dạng** (Tròn `○`: nhãn `0`, Tam giác `△`: nhãn `1`), cùng tâm cụm dấu `X` vàng.*

---

## Phần 5: Phân loại, Đánh giá tương quan và Hồi quy mở rộng (Mục 2.4)

### 5.1. So sánh các mô hình phân loại trên tỷ lệ `4:1`, `7:3`, `6:4` (38D gốc vs 13D PCA)
Để đánh giá toàn diện theo đúng yêu cầu, nhóm triển khai **04 thuật toán** thuộc **03 nhóm** trên **03 tỷ lệ chia Train:Validation** (`4:1` $\rightarrow$ 3.979:995; `7:3` $\rightarrow$ 3.481:1.493; `6:4` $\rightarrow$ 2.984:1.990) ở cả không gian **gốc 38 chiều** và **giảm chiều PCA 13 chiều** (giữ ~72,4% phương sai).

| Tỷ lệ | Không gian | Mô hình | Train Acc | Val Acc | Gap (Train−Val) | Balanced Acc | F1-Score | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **4:1** | Gốc (38D) | `GaussianNB` (Sinh) | 0,8892 | 0,8864 | +0,0027 | 0,9218 | 0,8120 | 0,9829 |
| **4:1** | Gốc (38D) | `DecisionTree` (Chưa hiệu chỉnh) | **1,0000** | 0,9357 | **+0,0643** | 0,9136 | 0,8699 | 0,9136 |
| **4:1** | Gốc (38D) | `DecisionTree` (Hiệu chỉnh `d=5`) | 0,9638 | **0,9457** | **+0,0181** | 0,9298 | **0,8911** | **0,9719** |
| **4:1** | Gốc (38D) | `LogisticRegression` (Tuyến tính, `C=1`) | 0,9970 | **0,9869** | +0,0100 | **0,9859** | **0,9738** | **0,9996** |
| **4:1** | Gốc (38D) | `SVM-RBF` (Phi tuyến, `C=1`) | 0,9967 | 0,9769 | +0,0198 | 0,9710 | 0,9535 | 0,9980 |
| **4:1** | PCA (13D) | `GaussianNB` (Sinh) | 0,9565 | **0,9427** | +0,0138 | 0,9360 | **0,8885** | **0,9895** |
| **4:1** | PCA (13D) | `DecisionTree` (Hiệu chỉnh `d=5`) | 0,9719 | 0,9417 | +0,0301 | 0,9285 | 0,8845 | 0,9667 |
| **4:1** | PCA (13D) | `LogisticRegression` (`C=1`) | 0,9754 | 0,9638 | +0,0116 | 0,9473 | 0,9259 | 0,9950 |
| **4:1** | PCA (13D) | `SVM-RBF` (`C=1`) | 0,9824 | 0,9608 | +0,0216 | 0,9467 | 0,9206 | 0,9942 |
| **7:3** | Gốc (38D) | `GaussianNB` (Sinh) | 0,8897 | 0,8875 | +0,0022 | 0,9234 | 0,8137 | 0,9840 |
| **7:3** | Gốc (38D) | `DecisionTree` (Chưa / Hiệu chỉnh `d=5`) | 1,000 / 0,9655 | 0,9377 / 0,9444 | +0,0623 / +0,0211 | 0,9250 / 0,9303 | 0,8771 / 0,8892 | 0,9250 / 0,9747 |
| **7:3** | Gốc (38D) | `LogisticRegression` (`C=1`) | 0,9960 | **0,9879** | +0,0080 | **0,9856** | **0,9757** | **0,9996** |
| **7:3** | Gốc (38D) | `SVM-RBF` (`C=1`) | 0,9968 | 0,9745 | +0,0223 | 0,9694 | 0,9491 | 0,9975 |
| **7:3** | PCA (13D) | `GaussianNB` / `LogReg` / `SVM-RBF` | — | 0,9478 / 0,9511 / 0,9551 | — | — | 0,8982 / 0,9015 / 0,9101 | 0,9906 / 0,9929 / 0,9919 |
| **6:4** | Gốc (38D) | `GaussianNB` (Sinh) | 0,8884 | 0,8905 | -0,0020 | 0,9259 | 0,8180 | 0,9863 |
| **6:4** | Gốc (38D) | `DecisionTree` (Chưa / Hiệu chỉnh `d=5`) | 1,000 / 0,9658 | 0,9467 / 0,9518 | +0,0533 / +0,0141 | 0,9353 / 0,9359 | 0,8944 / 0,9026 | 0,9353 / 0,9802 |
| **6:4** | Gốc (38D) | `LogisticRegression` (`C=1`) | 0,9950 | **0,9894** | +0,0055 | **0,9855** | **0,9786** | **0,9995** |
| **6:4** | Gốc (38D) | `SVM-RBF` (`C=1`) | 0,9950 | 0,9784 | +0,0166 | 0,9720 | 0,9564 | 0,9980 |
| **6:4** | PCA (13D) | `GaussianNB` / `LogReg` / `SVM-RBF` | — | 0,9538 / 0,9613 / 0,9623 | — | — | 0,9100 / 0,9225 / 0,9240 | 0,9920 / 0,9940 / 0,9931 |

*(Toàn bộ 48 dòng kết quả chi tiết của cả cấu hình mặc định và hiệu chỉnh được lưu trong `reports/tables/09_ket_qua_phan_loai_toan_bo.csv`.)*

**Nhận xét so sánh các trường hợp:**
1. **`Logistic Regression` dẫn đầu tuyệt đối trên không gian gốc 38D:** Đạt `Val Acc = 0,9869 – 0,9894`, `F1 = 0,9738 – 0,9786` và `ROC-AUC = 0,9995 – 0,9996` ổn định trên cả 3 tỷ lệ chia. Điều này chứng tỏ ranh giới phân tách nguy cơ ung thư phổi trong không gian 38 chiều có cấu trúc tuyến tính cộng tính rất rõ rệt giữa các yếu tố nguy cơ.
2. **Hiệu ứng nghịch đảo thú vị của `Gaussian Naïve Bayes` khi giảm chiều PCA:** Trên dữ liệu gốc 38 chiều, `GaussianNB` chỉ đạt `Val Acc ≈ 0,886 – 0,891` (`F1 ≈ 0,812 – 0,818`). Tuy nhiên khi giảm xuống **13 chiều PCA**, độ chính xác của `GaussianNB` **tăng vọt +5,6 đến +6,3 điểm phần trăm** lên **`0,943 – 0,954`** (`F1 ≈ 0,889 – 0,910`)! Nguyên nhân toán học: trong không gian gốc, các biến như `smoker`, `smoking_years`, `cigarettes_per_day`, `pack_years` và các cột One-Hot có tương quan chéo rất mạnh, vi phạm giả định độc lập có điều kiện của Naïve Bayes khiến xác suất hậu nghiệm bị đếm lặp quá mức; phép biến đổi trực giao của PCA làm triệt tiêu tương quan tuyến tính giữa các trục, giúp giả định độc lập của `GaussianNB` được thỏa mãn tốt hơn hẳn.
3. **Các mô hình phân biệt (`LogisticRegression`, `SVM-RBF`) giảm nhẹ khi nén còn 13D:** Khi nén từ 38D xuống 13D (chỉ giữ ~72,4% phương sai), `LogisticRegression` giảm từ `~0,988` xuống `~0,951 – 0,964` và `SVM-RBF` giảm từ `~0,977` xuống `~0,955 – 0,962`, vì 25 thành phần sau tuy phương sai nhỏ nhưng vẫn chứa tín hiệu biên tinh tế của các triệu chứng đơn lẻ.
4. **Độ ổn định giữa 3 tỷ lệ chia `4:1`, `7:3`, `6:4`:** Với cỡ mẫu lớn ($N = 4.974$), ngay cả khi giảm tập huấn luyện xuống 60% (`6:4`, 2.984 mẫu), hiệu năng trên tập Validation hầu như không suy giảm (thậm chí `LogisticRegression` đạt `0,9894`), chứng minh mô hình hội tụ vững và dữ liệu giàu thông tin.

### 5.2. Phân tích hiện tượng Overfitting và hiệu quả của Regularization
Quan sát cột `Gap (Train − Val Accuracy)` trên Hình 8 và bảng số liệu cho thấy:
- **`Decision Tree` chưa hiệu chỉnh bị Overfitting rõ rệt:** Đạt `Train Acc = 1,0000` (ghi nhớ 100% tập huấn luyện) trên cả 3 tỷ lệ chia và cả 38D lẫn 13D, nhưng `Val Acc` chỉ đạt `0,9357 – 0,9467`, tạo độ chênh `Gap = +0,0533` đến **`+0,0643`** (vượt xa ngưỡng cảnh báo 0,03) và `ROC-AUC` tụt xuống `0,9136`.
- **Hiệu quả của Regularization:**
  - Với **`Decision Tree`**, áp dụng bộ tham số điều chuẩn (`max_depth=5`, `min_samples_leaf=10`, `ccp_alpha=0.001`) giúp kéo giảm mạnh `Gap` từ `+0,0643` xuống còn **`+0,0181`** (tỷ lệ 4:1) và **`+0,0141`** (tỷ lệ 6:4), đồng thời **tăng** `Val Acc` từ `0,9357` lên **`0,9457`** và `ROC-AUC` nhảy vọt từ `0,9136` lên **`0,9719`**.
  - Với **`SVM-RBF`**, giảm $C$ từ `1.0` xuống `0.5` giúp giảm `Gap` từ `+0,0198` xuống **`+0,0128`** (4:1) và **`+0,0124`** (6:4), đồng thời cải thiện nhẹ `Val Acc` (`0,9769` $\rightarrow$ `0,9789` ở 4:1).
  - Với **`Logistic Regression`**, giảm $C$ từ `1.0` xuống `0.1` thu hẹp `Gap` xuống dưới `0,009` nhưng không cần thiết giảm quá mạnh vì mô hình vốn ít overfit (`Gap ≤ 0,010`).
  - **`GaussianNB`** có độ lệch `Gap ≈ -0,002` đến `+0,003` — không overfit mà bị **underfit nhẹ do thiên kiến giả định độc lập** (khắc phục hiệu quả bằng PCA).

![So sánh hiệu năng phân loại và chẩn đoán Overfitting qua Train-Val Gap](figures/fig08_classification_overfit_reg.png)

*Hình 8: So sánh `Validation Accuracy` giữa không gian gốc 38D và PCA 13D ở tỷ lệ 4:1 (trái) và chẩn đoán Overfit qua độ chênh `Train - Val` trên dữ liệu gốc qua 3 tỷ lệ (phải).*

### 5.3. Trực quan hóa và đánh giá tương quan giữa Dự đoán – Thực tế (Mục 2.4b)
Trên tập Validation tỷ lệ `4:1` ($N = 995$, gồm 749 mẫu `0` và 246 mẫu `1`), kết quả định lượng mối tương quan giữa dự đoán và thực tế được tổng hợp như sau:

| Mô hình | Accuracy | F1-Score | ROC-AUC | Pearson $r$ ($\hat{p}$ vs $y$) | MCC | Cohen's $\kappa$ | Brier Score ($\downarrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GaussianNB` | 0,8864 | 0,8120 | 0,9829 | 0,7664 | 0,7598 | 0,7344 | 0,1099 |
| `DecisionTree (d=5)` | 0,9457 | 0,8911 | 0,9719 | 0,8789 | 0,8550 | 0,8550 | 0,0427 |
| **`LogisticRegression`** | **0,9869** | **0,9738** | **0,9996** | **0,9801** | **0,9652** | **0,9651** | **0,0074** |
| `SVM (RBF)` | 0,9769 | 0,9535 | 0,9980 | 0,9578 | 0,9382 | 0,9382 | 0,0154 |

![Ma trận nhầm lẫn của 4 mô hình đại diện trên tập Validation 4:1](figures/fig09_confusion_matrices.png)

*Hình 9: Ma trận nhầm lẫn trên tập Validation 4:1 ($N = 995$) của 4 mô hình phân loại đại diện.*

![Đường cong ROC và phân phối xác suất dự đoán theo nhãn thực tế](figures/fig10_pred_actual_correlation.png)

*Hình 10: Đường cong ROC (trái) và phân phối xác suất dự đoán $\hat{p}$ theo hai nhãn thực tế (phải).*

**Đánh giá mức độ phù hợp và giải thích:**
1. **`Logistic Regression` phù hợp nhất để triển khai thực tế:** Đạt tương quan gần như tuyệt đối với thực tế (`Pearson r = 0,9801`, `MCC = 0,9652`, `Kappa = 0,9651`, `Brier Score = 0,0074`), chỉ mắc **4 ca bỏ sót bệnh (FN)** và **9 ca báo động giả (FP)** trên 995 bệnh nhân. Trên Hình 10 (phải), hộp phân phối xác suất của hai nhãn tách sát về hai cực `0,0` và `1,0`, cho thấy mô hình không chỉ phân loại đúng mà xác suất dự đoán còn được hiệu chỉnh (calibrated) cực tốt, rất an toàn để làm điểm ngưỡng sàng lọc y tế.
2. **`SVM (RBF)` rất phù hợp làm mô hình phi tuyến dự phòng:** Đạt `MCC = 0,9382`, `Pearson r = 0,9578`, chỉ nhầm 10 FN và 13 FP, cung cấp lề quyết định mượt để chuyển sang bài toán hồi quy điểm nguy cơ.
3. **`Decision Tree (d=5)` phù hợp làm công cụ giải thích luật lâm sàng:** Dù `MCC = 0,8550` thấp hơn hai mô hình trên (25 FN, 29 FP) do ranh giới phân chia dạng bậc thang vuông góc kém mượt trên các biến liên tục (`pack_years`, `fev1_x10`, `crp_level`), cây quyết định lại dễ diễn giải thành quy tắc `IF-THEN` cho bác sĩ.
4. **`GaussianNB` KHÔNG phù hợp dùng trực tiếp trên 38D thô:** Dù đạt `ROC-AUC = 0,9829` và chỉ sót **2 ca FN** (`Recall = 99,19%`), nó lại tạo ra tới **111 ca dương tính giả (FP)** (`Brier Score = 0,1099`, `MCC = 0,7598`) vì các biến tương quan cao làm xác suất hậu nghiệm bị đẩy cực đoan về `1,0` cho các ca trung bình (cần qua bước trực giao hóa PCA mới nên sử dụng).

### 5.4. Chuyển bài toán phân loại về hồi quy từ hàm quyết định `SVM (RBF)` (Mục 2.4c)
Sử dụng hàm quyết định $y_{\text{score}}(\mathbf{x}) = \text{decision\_function}(\mathbf{x})$ của mô hình Nhóm 3 **`SVC(kernel='rbf', C=1.0)`** (huấn luyện riêng trên tập Train từng tỷ lệ để tránh rò rỉ) làm biến đầu ra liên tục, nhóm thực nghiệm **03 mô hình hồi quy** (`Ridge`, `SVR RBF`, `Random Forest Regressor`) trên dữ liệu nguyên bản (38 chiều) và dữ liệu giảm về còn **$1/3$ số chiều** (`PCA` 13 chiều). Bảng 8 tổng hợp kết quả thực nghiệm của 03 mô hình hồi quy trên hai không gian đặc trưng qua 03 tỷ lệ chia dữ liệu:

| Tỷ lệ | Không gian đầu vào | Mô hình hồi quy | RMSE ($\downarrow$) | MAE ($\downarrow$) | $R^2$ ($\uparrow$) | Pearson $r$ ($\uparrow$) |
|---|---|---|---:|---:|---:|---:|
| **4:1** | Nguyên bản (38D) | `Ridge` (Tuyến tính $L_2$) | 0,5988 | 0,4445 | 0,9155 | 0,9568 |
| **4:1** | Nguyên bản (38D) | **`SVR (RBF)`** | **0,0582** | **0,0487** | **0,9992** | **0,9998** |
| **4:1** | Nguyên bản (38D) | `Random Forest Reg` | 0,4663 | 0,3431 | 0,9487 | 0,9740 |
| **4:1** | Giảm 1/3 PCA (13D) | `Ridge` (Tuyến tính $L_2$) | 0,6835 | 0,4961 | 0,8899 | 0,9434 |
| **4:1** | Giảm 1/3 PCA (13D) | **`SVR (RBF)`** | **0,3441** | **0,2510** | **0,9721** | **0,9860** |
| **4:1** | Giảm 1/3 PCA (13D) | `Random Forest Reg` | 0,4507 | 0,3455 | **0,9521** | 0,9758 |
| **7:3** | Nguyên bản (38D) | `Ridge` / **`SVR (RBF)`** / `RF` | 0,588 / **0,062** / 0,458 | 0,430 / **0,054** / 0,346 | 0,912 / **0,999** / 0,947 | 0,955 / **1,000** / 0,973 |
| **7:3** | Giảm 1/3 PCA (13D) | `Ridge` / **`SVR (RBF)`** / `RF` | 0,728 / **0,375** / 0,510 | 0,539 / **0,268** / 0,397 | 0,865 / **0,964** / 0,934 | 0,930 / **0,982** / 0,966 |
| **6:4** | Nguyên bản (38D) | `Ridge` / **`SVR (RBF)`** / `RF` | 0,545 / **0,063** / 0,433 | 0,403 / **0,055** / 0,327 | 0,917 / **0,999** / 0,948 | 0,958 / **1,000** / 0,974 |
| **6:4** | Giảm 1/3 PCA (13D) | `Ridge` / **`SVR (RBF)`** / `RF` | 0,691 / **0,358** / 0,486 | 0,518 / **0,260** / 0,381 | 0,867 / **0,964** / 0,934 | 0,931 / **0,982** / 0,967 |

![So sánh hồi quy hàm quyết định SVM trên không gian nguyên bản 38D vs giảm 1/3 chiều PCA 13D](figures/fig11_regression_comparison.png)

*Hình 11: Tương quan giữa giá trị hồi quy dự đoán và `SVC.decision_function` thực tế ở tỷ lệ 4:1 trên 38D nguyên bản (hàng trên) và 13D giảm $1/3$ chiều (hàng dưới).*

**Phân tích và giải thích kết quả thực nghiệm (2.4c):**
1. **Tại sao `SVR (RBF)` đạt gần như hoàn hảo trên 38D (`R² = 0,9989 – 0,9992`, `RMSE ≈ 0,058 – 0,063`)?**  
   Bởi vì hàm mục tiêu $y_{\text{score}}(\mathbf{x})$ được sinh từ siêu phẳng trong không gian tái tạo hạt nhân Hilbert (RKHS) của chính kernel RBF $\exp(-\gamma \|\mathbf{x}-\mathbf{x}_i\|^2)$. Khi `SVR (RBF)` vận hành trên cùng không gian 38 chiều, hàm giả thuyết của SVR khớp gần như chính xác tuyệt đối dạng hàm mượt phi tuyến của `SVC`, chỉ chênh lệch nhỏ do tham số dung sai $\varepsilon = 0,1$ và hàm mất mát $\varepsilon$-insensitive thay cho hinge loss.
2. **Tại sao `Ridge Regression` chỉ đạt `R² ≈ 0,912 – 0,917` trên 38D và giảm xuống `0,865 – 0,890` trên 13D?**  
   Trên Hình 11 (cột trái), các điểm dự đoán của `Ridge` phân tán thành hình vòng cung/loa ở vùng `score > +1`: hàm quyết định của SVM RBF có độ cong phi tuyến bão hòa theo khoảng cách Gaussian, nên một siêu phẳng tuyến tính thuần túy như `Ridge` không thể biểu diễn được phần cong phi tuyến ở hai đầu biên.
3. **Tại sao khi giảm về $1/3$ số chiều (PCA 13D), `SVR` và `Ridge` sụt giảm rõ rệt còn `Random Forest` giữ vững ổn định (`R² ≈ 0,934 – 0,952`)?**  
   Phép giảm chiều PCA giữ 13 trục chỉ bảo tồn **~72,4% phương sai**, nghĩa là **~27,6% biến thiên còn lại** đã bị loại bỏ. Trong không gian 38D, khoảng cách Euclid $\|\mathbf{x} - \mathbf{x}_i\|^2$ trong kernel RBF phụ thuộc vào *toàn bộ* 38 tọa độ; khi mất 25 chiều sau, các điểm từng khác biệt ở các triệu chứng phụ bị chiếu chồng lên nhau, khiến `RMSE` của `SVR` tăng từ `0,058` lên `0,344` ($R^2$: `0,9992` $\rightarrow$ `0,9721`). Ngược lại, `Random Forest` chia cắt theo từng trục trực giao: trong không gian PCA 13D, trục `PC1` đã cô đọng phần lớn tín hiệu rủi ro ($r = 0,856$) giúp cây phân tách rất hiệu quả (ở tỷ lệ 4:1, $R^2$ thậm chí nhích nhẹ từ `0,9487` lên `0,9521`), bù đắp tốt cho phần thông tin đã mất.

---

## Phần 6: Kết luận và Hướng phát triển

### 6.1. Kết luận tổng kết
Dự án đã xây dựng và thực thi hoàn chỉnh quy trình Học máy chuẩn mực trên tập dữ liệu mới `lung_cancer.csv` (5.000 mẫu, 29 thuộc tính hỗn hợp số – phân loại):
1. **Tiền xử lý & Kiểm soát chất lượng dữ liệu (2.1):** Phát hiện và loại bỏ **26 bản ghi phi logic tuổi** (`smoking_years >= age` hoặc `education_years > age - 5`), chuyển đổi `OneHotEncoder(drop='first')` cho 3 biến lựa chọn 5 mức và chuẩn hóa `StandardScaler` thu được **4.974 mẫu × 38 đặc trưng** sạch.
2. **Phân tích thống kê & Giảm chiều (2.2):** So sánh `PCA` (`43,49%` phương sai ở 5 thành phần, `PC1 = 28,20%` tương quan $r=+0,856$ với đầu ra) và `TruncatedSVD` (`38,80%` phương sai, `SVD2` nắm trục rủi ro $r=+0,841$), trực quan hóa đủ 10 cặp không gian 2D cho 5 thành phần chính.
3. **Phân cụm không giám sát (2.3):** `K-Means` ($k=2$) đạt `Silhouette = 0,2461`, `ARI = 0,7840`, `NMI = 0,6646` và `Purity = 94,57%`, vượt trội `GMM (EM)` và tái hiện rõ hai nhóm hồ sơ lâm sàng tách biệt qua biểu đồ phân biệt đồng thời màu sắc (cụm) & hình dạng (nhãn).
4. **Phân loại, Tương quan & Hồi quy mở rộng (2.4):**
   - `Logistic Regression` đạt hiệu năng cao và cân bằng nhất trên 38D gốc (`Val Acc = 0,9869 – 0,9894`, `ROC-AUC = 0,9996`, `MCC = 0,9652`, `Brier = 0,0074`).
   - Phơi bày overfitting của `Decision Tree` chưa điều chuẩn (`Gap = +0,0643`) và khắc phục thành công bằng cắt tỉa (`max_depth=5`, `min_samples_leaf=10`, `ccp_alpha=0.001` $\rightarrow$ `Gap = +0,0181`, `Val Acc = 0,9457`).
   - Khám phá hiện tượng trực giao hóa của PCA giúp `GaussianNB` cải thiện vượt bậc (`0,8864` $\rightarrow$ `0,9427`).
   - Trong bài toán chuyển đổi hồi quy hàm quyết định SVM, `SVR (RBF)` đạt $R^2 = 0,9992$ trên 38D gốc và $0,9721$ khi nén còn $1/3$ số chiều (`PCA` 13D), vượt xa mô hình tuyến tính `Ridge` ($R^2 = 0,9155 \rightarrow 0,8899$).

### 6.2. Hạn chế và Hướng phát triển
- **Kiểm chứng trên dữ liệu bệnh viện đa trung tâm:** Dù dữ liệu hiện tại sạch và quy mô khá lớn (4.974 mẫu), các mô hình cần được kiểm định thêm trên dữ liệu lâm sàng thực tế từ nhiều bệnh viện (external validation) để đánh giá độ bền vững khi phân phối bệnh nhân thay đổi.
- **Tối ưu ngưỡng quyết định & Giải thích mô hình (`SHAP`):** Trong sàng lọc ung thư phổi, chi phí bỏ sót ca bệnh (False Negative) cao hơn nhiều so với báo động giả (False Positive). Có thể tinh chỉnh ngưỡng xác suất từ `0,50` xuống `0,35 – 0,40` cho `Logistic Regression` và kết hợp giá trị `SHAP` để giải thích đóng góp từng biến cho từng bệnh nhân cụ thể.
- **Thử nghiệm các phương pháp giảm chiều phi tuyến & Ensemble:** Mở rộng đối chiếu với `UMAP` / `KernelPCA` và thử nghiệm các mô hình tăng cường độ dốc (`XGBoost`, `LightGBM`) trong bài toán phân loại và hồi quy điểm nguy cơ.

---

## Tài liệu tham khảo

1. Kaggle Dataset: *Lung Cancer Prediction Dataset* (`lung_cancer.csv`, 5.000 bản ghi, 29 thuộc tính nhân khẩu học, phơi nhiễm môi trường, thói quen hút thuốc và chỉ số cận lâm sàng). URL: https://www.kaggle.com/datasets/dhrubangtalukdar/lung-cancer-prediction-dataset (Truy cập: 06/12/2026).
2. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. URL: https://jmlr.org/papers/v12/pedregosa11a.html (Truy cập: 06/12/2026).
3. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
4. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer.
5. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.). Springer.
