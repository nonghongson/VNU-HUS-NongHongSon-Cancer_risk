# Dự đoán nguy cơ mắc bệnh ung thư phổi (Lung Cancer Risk Prediction)

Dự án môn học Machine Learning - Trường Đại học Khoa học Tự nhiên (VNU-HUS).

## Tổng quan
- **Bài toán:** Phân loại nhị phân nguy cơ ung thư phổi (`0: Low`, `1: Med/High` gộp từ `Medium` và `High`).
- **Dữ liệu:** `data/raw/cancer patient data sets.csv` (1.000 dòng gốc $\rightarrow$ 152 bản ghi sau khi khử 848 dòng trùng lặp hoàn toàn $\rightarrow$ 53 hồ sơ lâm sàng/môi trường duy nhất khi loại trừ `Age`, `Gender`).
- **Phương pháp đánh giá:** Chạy đối chứng song song `StratifiedKFold` (152 mẫu) và **`StratifiedGroupKFold`** (gom nhóm theo 53 hồ sơ duy nhất để chống rò rỉ dữ liệu cận trùng lặp).

## Cấu trúc thư mục
- `data/raw/` — Dữ liệu gốc.
- `notebooks/Final_Lung_Cancer_Prediction.ipynb` — Notebook phân tích EDA, phân cụm K-Means và phân loại nhị phân.
- `reports/figures/` — Các biểu đồ kết quả được xuất tự động từ notebook.

## Cài đặt môi trường & Chạy lại
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/Final_Lung_Cancer_Prediction.ipynb
```
