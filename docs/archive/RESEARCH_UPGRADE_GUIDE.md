> **SUPERSEDED — ARCHIVED PLANNING DOCUMENT (2026-11-29).**
> This document records the pre-refactor literature analysis and upgrade proposal.
> It is **not** a results report and **must not be cited**. The implemented protocol
> is documented in [`../PROTOCOL_CHANGELOG.md`](../PROTOCOL_CHANGELOG.md); the
> normative research rules are in `AGENTS.md`. Numbers here are provisional and may
> not reproduce.

# Phân Tích Chuyên Sâu 7 Bài Báo Tham Khảo & Định Hướng Nâng Cấp Dự Án `cvd-risk-prediction-benchmark`

> **Cơ sở phân tích:** Tổng hợp trực tiếp từ 7 bài báo PDF trong `references/`, kết quả EDA thực nghiệm trên `data/cardio_train.csv` (70,000 dòng, 13 cột), và kiểm tra trực tiếp mã nguồn hiện tại của repo (`src/`, `configs/`, `docs/`).  
> **Nguyên tắc tuân thủ (`AGENTS.md`):** Mọi đề xuất nâng cấp đều phải chạy hoàn toàn không rò rỉ dữ liệu (*leakage-free*), phân tách rõ `RAW` vs. `CLEAN`, giữ nguyên khóa tập `final_test` 15% cho tới cổng P8, và báo cáo trung thực cả kết quả âm tính.

---

## Phần 1. Tổng Hợp & Đánh Giá Chuyên Sâu 7 Bài Báo Trong `references/`

### 1.1. Bảng Đối Chiếu Tổng Quan 7 Bài Báo

| Ký hiệu | Bài báo (Tác giả, Nơi công bố, Năm) | Tập dữ liệu | Kỹ thuật cốt lõi | Kết quả báo cáo (trên Kaggle 70k) | Đánh giá độ tin cậy & Rủi ro phương pháp luận |
|---|---|---|---|---|---|
| **P1** | *Cardiovascular Disease Detection using Ensemble Learning* (Alqahtani et al., Hindawi CIN, 2022) | Kaggle Sulianova 70k | Lọc ngoại lai IQR, lọc tương quan Pearson > 0.85, chọn đặc trưng RF, kết hợp ML Ensemble (XGB+KNN+DT) và stacking với DNN/KDNN | ML Ensemble Acc **88.70%**, AUC **0.93**; Stacked Acc **86.49%**, AUC **0.99** | **Rủi ro cao:** `StandardScaler` áp dụng toàn cục trước chia 70/30; không cross-validation; không khử trùng lặp; số liệu nội bộ mâu thuẫn (RF recall trong văn bản 80.03% vs. bảng 88.03%; Stacked AUC=99% cao phi lý dù Acc thấp hơn ML Ensemble). |
| **P2** | *Cardiovascular disease diagnosis: a holistic approach...* (Sadr et al., *Eur. J. Med. Res.*, 2024) | Sulianova 70k→62,267; Heart 1,190→918; Local 600→577 | Chia 80/20 + 10-fold CV; cân bằng dữ liệu chỉ trong fold train; nhị phân hóa `ap_hi`/`ap_lo` theo AHA; CNN-LSTM + KNN + XGB weighted voting | Accuracy **80.25%**, F1 **81.14%**, Recall **82.13%** (trên 62,267 mẫu; không báo AUC số học) | **Rủi ro trung bình:** Chia holdout trước & oversampling trong fold tốt, nhưng không công bố ngưỡng lọc 7,733 dòng (khó tái lập), mất thông tin khi nhị phân hóa huyết áp, thiếu AUC/calibration, không công bố siêu tham số. |
| **P3** | *Cardiovascular disease prediction using variational recurrent autoencoders with uncertainty estimation* (Das et al., *Scientific Reports*, 2026) | Heart 918; Sulianova 70k | Mở rộng mỗi bản ghi tĩnh thành chuỗi giả `T=5` view nhiễu Gaussian `N(0, (0.05s)^2)` + mask 10%; GRU-VRAE (41k params); MC Dropout (`M=30`) định lượng uncertainty & selective abstention; Brier/ECE/MCE/Slope/DCA; SHAP trên không gian tĩnh | VRAE Acc **96.1%**, F1 **96.0%**, AUC **0.977**, Brier **0.059**, ECE **0.018** | **Khung đánh giá calibration/uncertainty rất chuẩn, nhưng kết quả phân loại bất thường:** Ngay cả CatBoost trên tĩnh trong bài cũng đạt tới F1 **0.920** (cao hơn ~20 điểm so với chuẩn sạch ~0.72–0.74). Phóng đại chuỗi giả + reconstruction có thể khiến mô hình học vẹt phân bố hoặc rò rỉ ngầm; cần kiểm chứng độc lập trên pipeline sạch của dự án. |
| **P4** | *Effective Heart Disease Prediction Using Machine Learning Techniques* (Bhatt et al., MDPI *Algorithms*, 2023) | Sulianova 70k→57,155 (hoặc ~59,000) | Cắt phân vị 2.5%–97.5% trên `ap_hi`, `ap_lo`, `height`, `weight`; rời rạc hóa toàn bộ đặc trưng (BMI, MAP, Age bins); phân cụm *k-modes* (Huang init, `k=2`) tách theo giới tính; MLP/RF/XGB + GridSearchCV | MLP (CV) Acc **87.28%**, AUC **0.95**; RF/XGB AUC **0.95** | **Rủi ro cao:** Thừa nhận không có tập final holdout tách biệt; khả năng cao fit *k-modes* trước khi chia 80/20; cắt 2.5%–97.5% loại bỏ tới ~18.4% mẫu (mất cả bệnh nhân tăng huyết áp nặng thực sự); không khử trùng lặp. |
| **P5** | *Hybrid quantum–classical ensemble model for enhanced CVD risk prediction...* (Gupta et al., *Discover Computing*, 2026) | Sulianova 70k | Lọc sinh lý AHA tường minh (`ap_hi [80,240]`, `ap_lo [50,150]`, `h [120,210]`, `w [30,200]`); tạo `BMI`, `PP`, `MAP`, `ObesityClass`, `BPGroup`, `AgeGroup`; `RobustScaler` **chỉ cho linear/SVM/QSVC**; Soft voting RF+LGBM+XGB `w=(0.30, 0.35, 0.35)`; QSVC 4-PCA; kiểm định Wilcoxon & Bootstrap CI; Ablation từng nhóm feature | LightGBM AUC **0.8021**, XGB Acc **0.7380**, Ensemble Acc **0.7375**, AUC **0.8012**, F1 **0.7221** | **Chuẩn mực và trung thực nhất trong 7 bài:** Chỉ số AUC ~0.80 / Acc ~73.8% khớp hoàn toàn với trần hiệu năng thực tế của bộ Sulianova. Công bố thẳng thắn `Wilcoxon p ≈ 0.0625` (ensemble chưa vượt XGBoost có ý nghĩa thống kê). |
| **P6** | *HyCARD-Net: A Synergistic Hybrid Intelligence Framework...* (Das Gupta et al., arXiv:2601.17767v1, 2026) | Sulianova 70k→62,267; Heart 1,190→918 | Cấu trúc gần như trùng lặp hoàn toàn với P2 (CNN-LSTM + KNN + XGB voting theo validation accuracy, nhị phân hóa huyết áp AHA); bổ sung bảng thời gian huấn luyện/tham số & paired t-test | Sulianova Acc **82.30%**, F1 **83.50%** (Dataset II 97.10%) | **Cảnh báo liêm chính nghiên cứu:** Là arXiv preprint chưa bình duyệt; lặp lại toàn bộ thiết kế/dataset của P2 nhưng nâng đều ~2% và không trích dẫn P2; dùng paired t-test thông thường cho 10-fold CV (anti-conservative). |
| **P7** | *Interpretable machine learning model for CVD risk prediction: a feature decomposition-based study* (Yu et al., *BMC Public Health*, 2025) | Sulianova 68,205 | Mạng phân rã đặc trưng dư thừa (FDDL: các block kết nối hiệu `input - output` + Dot-product Attention qua bộ nhớ); weighted BCE `[1.0, 1.1]`; Gaussian noise `N(0, 0.01)` + hoán vị đặc trưng 5% cùng lớp; SHAP global + waterfall cá thể | FDDL Acc **75.52%**, F1 **0.7522**, AUC **0.7643** (LightGBM AUC **0.7394**) | **Mức AUC thực tế, nhưng thiếu kiểm định sâu:** Chỉ chia đơn lẻ 80/20 không lặp CV/seed; dùng đặc trưng thô (không có `BMI`, `MAP`, `PP`); kiến trúc FDDL chi tiết để ở bảng phụ lục nên khó tái lập chính xác tuyệt đối. |

### 1.2. Đánh Giá Tổng Hợp: Ý Tưởng Xuất Sắc Nào Áp Dụng Được Cho Dự Án?

#### Nhóm A — Ý tưởng xuất sắc, độ tin cậy cao, áp dụng được ngay:
1. **Phân tách bộ tiền xử lý theo họ mô hình + `RobustScaler` cho dữ liệu có ngoại lai huyết áp (từ P5):** P5 chứng minh chỉ scale cho các mô hình nhạy khoảng cách (`LR`, `SVM`, `MLP`, `QSVC`) bằng `RobustScaler` (dựa trên median/IQR), còn tree/GBDT giữ nguyên thang đo thô. Đặc biệt trên nhánh `RAW` của dataset (nơi `ap_hi` đạt 16,020 và `std = 154.0`), dùng `StandardScaler` hiện tại sẽ ép gần hết bệnh nhân thực vào một dải cực hẹp quanh 0; `RobustScaler` giải quyết trực diện vấn đề này.
2. **Ensemble Soft Voting trọng số tối ưu trên nhánh validation (từ P5):** Kết hợp 3 bộ học cây bổ trợ nhau (`RF + LightGBM + XGBoost`, trong dự án có thể mở rộng thêm `CatBoost`) giúp giảm phương sai dự báo và giữ AUC ổn định ngang hoặc nhỉnh hơn mô hình đơn lẻ tốt nhất (`0.8012`), kèm ablation minh bạch.
3. **Bộ chỉ số & chẩn đoán Calibration + Decision Curve + Selective Prediction đầy đủ (từ P3):** Bên cạnh `ECE` và `Brier` đã có, P3 dùng thêm **MCE (Maximum Calibration Error)**, **Calibration Slope & Intercept**, và **Decision Curve Analysis (Net Benefit)** theo ngưỡng lâm sàng, cùng đường cong **Selective Prediction** (bỏ phiếu hoãn trên 10%–40% ca bất định nhất).
4. **Học tăng cường khả năng chống nhiễu đo lường bằng nhiễu Gaussian nhỏ & hoán vị trong lớp khi huấn luyện Neural Network (từ P7 & P3):** `N(0, 0.01)` trên các biến số thực đã chuẩn hóa trong tập train giúp mô hình mạng nơ-ron/MLP tránh khớp quá mức vào sai số làm tròn khi đo huyết áp (vốn bị làm tròn hàng chục 110, 120, 130 rất nặng trong dataset Sulianova).
5. **Giải thích SHAP đa tầng + Waterfall ca bệnh cụ thể (từ P7 & P3):** Đồng thuận từ P3, P5, P7 chỉ ra bộ tứ đặc trưng dẫn đầu là `age`, `ap_hi`/`ap_lo`, `cholesterol`, `bmi`/`weight` (và `pulse_pressure` khi có feature engineering). P3 đề xuất bọc hàm dự báo Monte Carlo để tính SHAP trực tiếp trên không gian đặc trưng gốc; P7 minh họa **SHAP beeswarm** và **SHAP waterfall cho ca đơn lẻ** rất thuyết phục cho bài báo y khoa.

#### Nhóm B — Ý tưởng cần điều chỉnh / kiểm chứng chặt chẽ trước khi tin dùng:
1. **Phân rã đặc trưng dư thừa + Attention (FDDL từ P7) & VRAE + MC Dropout (từ P3):** Đáng thử nghiệm như mô hình neural mở rộng ở P1 hoặc đối chứng ở P5/C3, **nhưng phải chạy trên đúng quy trình chia tách chống rò rỉ của dự án** (`train_fit`/`cal`/`val` tách theo hash 11 đặc trưng) để kiểm tra mức AUC thực (dự kiến thực tế chỉ ~0.77–0.80 chứ không phải 0.96 như P3).
2. **Phân cụm *k-modes* theo giới tính (từ P4):** Không được phép nhồi đặc trưng cụm phân trên toàn bộ dữ liệu vào P1 (vì gây rò rỉ), nhưng hoàn toàn có thể đóng gói thành một transformer `fit()` chỉ trên tập train để làm ablation ở P2/P5 xem có thực sự cải thiện AUC hay chỉ tạo gain ảo do rò rỉ như P4.

#### Nhóm C — Ý tưởng KHÔNG nên áp dụng hoặc đưa vào làm đối chứng Pitfall (P2):
1. **Nhị phân hóa hoàn toàn `ap_hi` / `ap_lo` (P2, P6) hoặc rời rạc hóa toàn bộ biến liên tục (P4):** GBDT cần giá trị liên tục của tuổi, BMI, huyết áp tâm thu/tâm trương để tìm điểm chia tối ưu; xóa bỏ thông tin định lượng khiến mất độ phân giải rủi ro (đặc biệt ảnh hưởng xấu tới hiệu chỉnh xác suất và dự báo bảo toàn conformal). Tuy nhiên giữ các cột mức độ phân tầng *bổ sung song song* (ví dụ `bp_stage`, `obesity_class`) lại có ích cho mô hình tuyến tính và phân tích nhóm con.
2. **QSVC mạch lượng tử 4-PCA (P5):** Trên 70,000 dòng, ma trận kernel lượng tử $O(N^2)$ quá chậm cho budget Kaggle/Colab free tier và bắt buộc nén xuống 4 chiều PCA làm mất thông tin nghiêm trọng (AUC chỉ 0.7849 < LightGBM 0.8021). Không ưu tiên cài đặt trong benchmark chính.
3. **Loại bỏ ngoại lai theo phân vị cứng 2.5%–97.5% (P4) hoặc xóa ~11% không rõ tiêu chí (P2, P6):** Làm mất hàng nghìn bệnh nhân tăng huyết áp giai đoạn 2–3 có thật, gây thiên lệch chọn mẫu (*selection bias*). Tiếp tục giữ định nghĩa `CLEAN` dựa trên ngưỡng sinh lý tường minh như `AGENTS.md` yêu cầu.

---

## Phần 2. Phân Tích Khai Thác Tối Đa Dữ Liệu Thực Tế `data/cardio_train.csv`

Kết quả EDA chạy trực tiếp trên 70,000 bản ghi (`34,979` ca bệnh `49.97%` / `35,021` ca không bệnh `50.03%`) cho thấy 5 đặc tính dữ liệu then chốt mà code hiện tại chưa khai thác hết:

1. **Nghịch lý tụt huyết áp (`Hypotension`) trong `compute_bp_stage` hiện tại:**
   - Theo thống kê thực tế trên `data/cardio_train.csv`: nhóm **Normal thực sự** (`ap_hi < 120` & `ap_lo < 80`) có tỷ lệ mắc bệnh chỉ **22.2%**, trong khi nhóm **Hypotension** (`ap_hi < 90` hoặc `ap_lo < 60`) có tỷ lệ bệnh lên tới **41.1%** (`Stage 1`: **45.2%**, `Stage 2`: **84.4%**, `Crisis`: **87.5%**).
   - Hàm phân tầng huyết áp hiện tại của repo gộp cả Hypotension vào mức `0 (Normal)`. Điều này tạo ra vùng phi đơn điệu ngay tại mức 0 (làm nhiễu tín hiệu cho mô hình tuyến tính và làm yếu ràng buộc đơn điệu trên `bp_stage`).
2. **Độ lệch cực lớn ở nhánh `RAW` làm méo `StandardScaler`:**
   - Trên toàn bộ `70,000` dòng trước lọc: `ap_hi` có `mean=128.8`, `std=154.0` (`min=-150`, `max=16020`); `ap_lo` có `mean=96.6`, `std=188.5` (`min=-70`, `max=11000`).
   - Khi chạy nhánh `RAW`, các mô hình `linear` và `mlp` dùng `StandardScaler` bị nén chặt toàn bộ giá trị huyết áp hợp lệ (`90–180`) vào khoảng độ rộng ~`0.5` độ lệch chuẩn, khiến mô hình tuyến tính và MLP trên `RAW` sụt giảm chất lượng nặng so với khi dùng `RobustScaler` hoặc biến đổi quantile/winsorize bên trong fold train.
3. **Sức mạnh của biến tương tác phi tuyến & chỉ số gộp đa yếu tố nguy cơ:**
   - Tương quan điểm-nhị phân (*point-biserial*) trên dataset thực cho thấy biến tương tác đạt độ tương quan với `cardio` **cao hơn mọi biến đơn lẻ**:
     - `risk_score` (tổng 4 cờ: béo phì BMI≥30 + tăng HA + cholesterol≥2 + glucose≥2): **$r = 0.2893$** (tỷ lệ bệnh tăng đều qua từng nấc: `score=0 → 20.3%`, `1 → 44.3%`, `2 → 61.5%`, `3 → 70.1%`, `4 → 74.7%`).
     - `age_years * cholesterol`: **$r = 0.2545$** (vượt cả `age_years` `0.2382` lẫn `cholesterol` `0.2211`).
     - `age_years * bmi`: **$r = 0.2490$**.
     - `hypertensive` (cờ nhị phân AHA): **$r = 0.2384$**.
     - `map_bp * cholesterol`: **$r = 0.1405$** (cao gần gấp đôi `map_bp` đơn lẻ `0.0810`).
4. **Hiệu ứng nhiễu gây nhiễu hợp lực giữa `smoke`/`gender` và `age`:**
   - Tỷ lệ hút thuốc ở nữ chỉ **1.8%** vs. nam **21.9%**, nhưng nhóm hút thuốc trẻ tuổi hơn nên tương quan biên của `smoke` có dấu âm nhẹ (`-0.0155`) và `gender` gần bằng 0 (`0.0081`). Vì vậy mô hình cần tương tác rõ ràng (`gender × smoke`, `age × smoke`) hoặc kiểm tra subgroup sâu hơn trong P6/P7 để giải thích chính xác yếu tố gây nhiễu (*confounding*) này trong bài báo.
5. **Tiềm năng chưa khai thác trong Optuna Tuning & Ensemble:**
   - Hiện tại `tuning.py` cho `lightgbm` và `xgboost` mới tìm trên 3 siêu tham số (`learning_rate`, `max_depth`, `n_estimators`), bỏ qua các siêu tham số điều chuẩn quyết định hiệu năng trên dữ liệu tabular nhiễu 70k dòng (`num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `l2_leaf_reg`).
   - Đồng thời P1 chưa có mô hình **Weighted Ensemble / OOF Stacking** (vốn là mũi nhọn ở P5, P2, P6) để đối chiếu xem tổ hợp `LightGBM + CatBoost + XGBoost (+ MLP)` có vượt đáng kể các mô hình đơn lẻ trên CV sạch hay không.

---

## Phần 3. Định Hướng Sửa Code Chi Tiết (Theo Từng Khía Cạnh & Theo File)

> **Lưu ý:** Phần dưới đây định hướng **nên sửa file nào** và **thay đổi đặc tính gì**, dựa trên cấu trúc thực tế của repo hiện tại (`src/core`, `src/data`, `src/features`, `src/models`, `src/uncertainty`, `src/evaluation`, `src/explainability`, `src/pipelines`, `src/reporting`, `configs`, `tests`), không ràng buộc dòng code cụ thể.

### 3.1. Nhóm 1 — Data Processing & Cleaning (`RAW` vs `CLEAN` & Ngưỡng AHA)

- **[configs/clean_thresholds.yaml](file:///home/hoangtung386/Research/Cardiovascular_Disease/configs/clean_thresholds.yaml)**
  - **Thay đổi đặc tính:** Bổ sung thêm biến thể nhạy (*sensitivity variant*) đối chứng với tài liệu tham khảo — cụ thể là bộ ngưỡng chuẩn AHA từ P5 (`CLEAN_STRICT_AHA`: `ap_hi [80, 240]`, `ap_lo [50, 150]`, `height [120, 210]`, `weight [30, 200]`) và tùy chọn so sánh cắt phân vị 2.5%–97.5% từ P4 (`CLEAN_QUANTILE_P4`, chỉ phục vụ bảng phân tích độ nhạy ở P0/P2 để chứng minh việc cắt phân vị làm mất bệnh nhân tăng huyết áp nặng thực sự).
- **[src/core/config_schema.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/core/config_schema.py)** & **[src/data/variants.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/data/variants.py)**
  - **Thay đổi đặc tính:** Mở rộng schema ngưỡng `CleanThresholds` để hỗ trợ chế độ lọc phân vị (*quantile trim*) bên cạnh lọc cận cố định và sửa lỗi đánh máy bảo thủ; đồng thời bổ sung thống kê kiểm tra độ lệch cân bằng nhãn (`target_balance_delta` trước/sau lọc theo phong cách kiểm chứng không thiên lệch của P5) vào hàm phân tích độ nhạy của P0.

### 3.2. Nhóm 2 — Feature Engineering (`src/features/` & `src/core/constants.py`)

- **[src/core/constants.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/core/constants.py)** & **[src/core/types.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/core/types.py)**
  - **Thay đổi đặc tính:** Hỗ trợ nhiều mức bộ đặc trưng rõ ràng hơn cho thử nghiệm ablation: giữ `raw_only` (11 biến gốc) và tách phần nâng cao thành `engineered` (bộ cơ bản hiện tại gồm BMI, MAP, Pulse Pressure, BP ratio, BP stage, metabolic load) vs. `engineered_extended` (bổ sung đặc trưng tương tác, phân nhóm lâm sàng và điểm nguy cơ đa yếu tố). Cập nhật danh sách cột liên tục/phân loại tương ứng và danh sách `CATEGORICAL_LEVELS` cố định để `OneHotEncoder` không bao giờ phát sinh cảnh báo ở các fold nhỏ.
- **[src/features/engineering.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/features/engineering.py)**
  - **Thay đổi đặc tính:**
    1. **Tách riêng trường hợp tụt huyết áp (`is_hypotensive`)** khỏi mức `0 (Normal)` trong `compute_bp_stage` (hoặc ánh xạ thành cờ nhị phân tách biệt) để `bp_stage` phản ánh chính xác xu hướng tăng đơn điệu rủi ro bệnh tim mạch từ Normal (22.2%) → Crisis (87.5%) mà không bị nhóm Hypotension (41.1%) kéo lệch đáy.
    2. **Bổ sung nhóm đặc trưng giá trị gia tăng từ P5 & EDA thực nghiệm** trong preset `engineered_extended`: tương tác nhân quả y khoa (`age_x_cholesterol`, `age_x_bmi`, `age_x_ap_hi`, `map_x_cholesterol`), chỉ số lâm sàng bổ trợ (`proportional_pp = pulse_pressure / map_bp`, `risk_score` tổng hợp 4 yếu tố nguy cơ, `obesity_class` theo WHO 0/1/2, `age_group` theo P5 <40 / 40–55 / ≥55, và cờ AHA nhị phân `bp_hi_abnormal` / `bp_lo_abnormal` theo P2 để mô hình tuyến tính học ngưỡng cắt dễ hơn).
    3. **Hỗ trợ chọn bộ chuẩn hóa (`scaler_type: standard | robust`)** trong `build_preprocessing_pipeline` dành cho họ `linear`: cho phép cấu hình `RobustScaler` (hoặc Winsorizer fit trên fold train + `StandardScaler`) nhằm ngăn chặn giá trị ngoại lai `ap_hi = 16020` phá hỏng toàn bộ phân bố đầu vào của `LogisticRegression` và `MLP` trên nhánh `RAW`.
    4. **Bảo vệ tương thích với Ràng buộc Đơn điệu (C3-A):** Đảm bảo các đặc trưng tương tác/không đơn điệu giữ tách biệt rõ trong cấu hình `tree`, không vô tình gán ràng buộc đơn điệu sai chiều lên biến không có tính đơn điệu y khoa (như `is_hypotensive`).

### 3.3. Nhóm 3 — Model Training, Tuning & Ensemble (`src/models/` & `configs/models.yaml`)

- **[configs/models.yaml](file:///home/hoangtung386/Research/Cardiovascular_Disease/configs/models.yaml)**
  - **Thay đổi đặc tính:** Cho phép cấu hình danh sách bộ đặc trưng (`feature_sets`) bao gồm cả `engineered_extended`; bổ sung khai báo cho mô hình tổ hợp mới (`soft_voting_ensemble` gồm RF+LightGBM+XGBoost hoặc top GBDTs như P5, và `stacking_ensemble` dùng OOF meta-learner LogisticRegression trên các mô hình gốc); bổ sung cấu hình tùy chọn `scaler_type` và mở rộng nhẹ không gian tìm kiếm Optuna vẫn giữ đúng **ngân sách thử nghiệm công bằng giữa các mô hình** như quy định `AGENTS.md`.
- **[src/models/tuning.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/models/tuning.py)**
  - **Thay đổi đặc tính:** Mở rộng không gian siêu tham số của Optuna cho các bộ học mạnh nhất trên dữ liệu tabular có nhiễu:
    - Với `lightgbm`: thêm `num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`.
    - Với `xgboost`: thêm `min_child_weight`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`.
    - Với `catboost`: thêm `l2_leaf_reg`, `subsample` / `rsm`.
    - Với `mlp`: thêm lựa chọn hàm kích hoạt / tốc độ học / `early_stopping` ổn định hơn và tùy chọn `GaussianNoise` / L2 `alpha`.
    *(Mọi mở rộng vẫn dùng chung một `n_trials` & `inner_folds` trên mỗi model để đảm bảo so sánh công bằng).*
- **[src/models/registry.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/models/registry.py)**
  - **Thay đổi đặc tính:**
    1. Bổ sung **Fold-Safe Soft-Voting Ensemble** (trọng số cấu hình hoặc tối ưu trên inner OOF, lấy cảm hứng từ P5) và **OOF Stacking Classifier** (`StackingClassifier` nội bộ CV của sklearn dùng dự báo xác suất từ top GBDTs + MLP/LR ghép qua meta-learner `LogisticRegression`). Lưu ý truyền đúng `model_family` riêng cho từng mô hình con trong ensemble (nhánh `tree` không OHE/scale cho GBDT, nhánh `linear` có `RobustScaler`+OHE cho MLP/LR) để tránh phá vỡ ưu thế của từng họ mô hình.
    2. Bổ sung **mô hình Neural Network chuẩn hóa nhiễu / Residual Decomposition (FDDL-inspired từ P7 + MC Dropout từ P3)** dưới dạng estimator tương thích sklearn (nếu chạy bằng PyTorch nhẹ trên CPU/Colab T4), cho phép P1/P5 đánh giá công bằng xem mạng nơ-ron có kiến trúc phân rã đặc trưng hay tiêm nhiễu Gaussian có thực sự tiệm cận được GBDT khi loại bỏ rò rỉ dữ liệu hay không.

### 3.4. Nhóm 4 — Pitfall Audit & Confident Learning / C3 Ablations (`src/pipelines/p2_pitfalls.py`, `p5_c3_ablations.py`)

- **[configs/pitfalls.yaml](file:///home/hoangtung386/Research/Cardiovascular_Disease/configs/pitfalls.yaml)** & **[src/pipelines/p2_pitfalls.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/pipelines/p2_pitfalls.py)**
  - **Thay đổi đặc tính:** Mở rộng bảng kiểm toán rò rỉ P2 bằng **2–3 bẫy thực tế trực tiếp trích xuất từ 7 bài báo** để lý giải định lượng cho sự chênh lệch giữa ~0.80 AUC sạch và 0.87–0.97 AUC trong y văn:
    - *Bẫy phân cụm / tiền xử lý toàn cục trước khi tách dữ liệu* (tái hiện sai lầm kiểu P4/P1: fit scaler + phân cụm *k-means/k-modes* + loại ngoại lai xong mới split).
    - *Bẫy nhân bản / tăng cường dữ liệu nhiễu trước khi split* (tái hiện cơ chế kiểu P3 nếu bản sao nhiễu của cùng 1 bệnh nhân rơi vào cả train và validation/test).
- **[configs/c3_experiments.yaml](file:///home/hoangtung386/Research/Cardiovascular_Disease/configs/c3_experiments.yaml)** & **[src/pipelines/p5_c3_ablations.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/pipelines/p5_c3_ablations.py)**
  - **Thay đổi đặc tính:** Bên cạnh C3-A (Monotonic LightGBM) và C3-B (Confident Learning reweight), bổ sung nhánh thực nghiệm **Ablation đặc trưng lâm sàng** (`raw_only` vs `engineered` vs `engineered_extended`) theo chuẩn bảng ablation của P5 (đo chính xác mức đóng góp ΔAUC và ΔBrier khi bỏ từng nhóm PP, MAP, tương tác), đồng thời kiểm tra ảnh hưởng của ensemble so với GBDT đơn lẻ bằng kiểm định **Nadeau-Bengio & Wilcoxon** (ghi nhận trung thực kết quả có ý nghĩa thống kê hay không như tinh thần P5).

### 3.5. Nhóm 5 — Calibration, Uncertainty & Conformal Prediction (`src/uncertainty/`, `src/evaluation/`)

- **[src/uncertainty/calibration.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/uncertainty/calibration.py)** & **[src/evaluation/metrics.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/evaluation/metrics.py)**
  - **Thay đổi đặc tính:** Lấy chuẩn báo cáo của **P3 (Das et al., 2026)**: bổ sung tính toán **MCE (Maximum Calibration Error)**, **Calibration Slope & Intercept** (hồi quy logistic trên logit dự báo vs nhãn thật), và hàm tính **Decision Curve Analysis (Net Benefit)** ở dải ngưỡng lâm sàng (ví dụ 0.10–0.80). Điều này giúp P3 và P8 không chỉ dừng ở `ECE < 0.02` mà chứng minh trực tiếp lợi ích lâm sàng (*clinical utility*) của xác suất đã hiệu chỉnh.
- **[src/uncertainty/selective.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/uncertainty/selective.py)** & **[src/pipelines/p4_conformal.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/pipelines/p4_conformal.py)**
  - **Thay đổi đặc tính:** Mở rộng đánh giá Selective Prediction theo phong cách P3: bổ sung báo cáo độ chính xác & F1 có điều kiện tại các ngưỡng cắt hoãn cố định (ví dụ abstention 10%, 25%, 40% hoặc ngưỡng phân vị 75th/90th của bất định) và đối chiếu trực tiếp cách xếp hạng bất định bằng **độ rộng khoảng tin cậy / APS score** vs **ensemble variance** giữa các mô hình thành viên (phù hợp GBDT, không bắt buộc phụ thuộc MC Dropout nặng).
- **[src/evaluation/significance.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/evaluation/significance.py)**
  - **Thay đổi đặc tính:** Bổ sung **kiểm định DeLong** (so sánh cặp đường cong ROC-AUC trên tập test/holdout cuối ở P8) và **kiểm định McNemar** (so sánh cặp độ chính xác dự báo nhãn nhị phân) từ P3, hoạt động song song với Nadeau-Bengio & Wilcoxon hiện có cho kết quả CV lặp.

### 3.6. Nhóm 6 — Data Visualization, Explainability & Paper Assets (`src/reporting/`, `src/explainability/`, `src/pipelines/p0,p1,p3,p6,p7,p8`)

- **[src/reporting/plots.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/reporting/plots.py)** & **[src/pipelines/p0_audit.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/pipelines/p0_audit.py)**
  - **Thay đổi đặc tính:** Nâng cấp trực quan hóa 300 dpi cho bài báo khoa học:
    - **P0 Visualization mới (từ insight EDA thực tế):** Biểu đồ **Heatmap tỷ lệ CVD theo `cholesterol × age_band`** (minh họa rõ xu hướng tăng đơn điệu 25.1% → 78.7%), biểu đồ **tỷ lệ CVD qua từng mức `BP Stage` chi tiết có tách `Hypotension` vs `Normal`**, và đồ thị **phân bố ngoại lai huyết áp dạng log/biểu đồ hộp** giải thích vì sao `RAW` cần `RobustScaler`.
    - **P3 Visualization mới:** Bổ sung đồ thị **Decision Curve Analysis (Net Benefit)** so sánh *Model đã calibrate* vs *Chưa calibrate* vs *Treat All / Treat None*.
    - **P7 Visualization mới (từ P7 & P3):** Thay vì chỉ có biểu đồ cột `mean(|SHAP|)`, bổ sung **SHAP Beeswarm summary plot** (dải màu Xanh→Đỏ thể hiện chiều tác động lâm sàng), **SHAP Dependence plot** cho top-4 đặc trưng (`age_years`, `ap_hi`, `cholesterol`, `bmi`), và **SHAP Waterfall cá thể** cho ca điển hình (ví dụ: 1 ca True Positive nguy cơ cao, 1 ca False Negative/biên mờ).
- **[src/explainability/shap_analysis.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/explainability/shap_analysis.py)** & **[src/pipelines/p7_explainability.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/pipelines/p7_explainability.py)**
  - **Thay đổi đặc tính:** Trả về kèm bảng dữ liệu giá trị đặc trưng đã biến đổi (`X_sample_trans`) và giá trị nền (`base_value`) để `plots.py` dựng được Beeswarm, Dependence và Waterfall; đồng thời hỗ trợ gộp giá trị SHAP của các cột One-Hot về lại đặc trưng gốc (như kỹ thuật của P3) nếu chạy SHAP trên nhánh `linear`/`mlp`.
- **[src/reporting/tables.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/reporting/tables.py)**, **[src/pipelines/p8_paper_assets.py](file:///home/hoangtung386/Research/Cardiovascular_Disease/src/pipelines/p8_paper_assets.py)** & **[results/related_work_TEMPLATE.csv](file:///home/hoangtung386/Research/Cardiovascular_Disease/results/related_work_TEMPLATE.csv)**
  - **Thay đổi đặc tính:** Mở rộng bộ bảng LaTeX (`booktabs`) ở P8 để xuất thêm bảng **Feature Engineering & Ensemble Ablation** (theo mẫu bảng P5) và bảng **Calibration + Clinical Utility (ECE, MCE, Brier, Slope, Net Benefit)** (theo mẫu P3). Giữ đúng quy tắc `AGENTS.md`: `related_work_TEMPLATE.csv` chỉ bổ sung/cập nhật khi có xác nhận rà soát của nhóm nghiên cứu từ các bài báo gốc.

---

## Phần 4. Bảng Tóm Tắt Thứ Tự Ưu Tiên Triển Khai Cho Team

| Thứ tự ưu tiên | File cần chỉnh sửa | Đặc tính thay đổi cốt lõi | Tác động kỳ vọng |
|---|---|---|---|
| **P1 — Cao nhất (Sửa chất lượng mô hình & feature)** | `src/core/constants.py`, `src/core/types.py`, `src/features/engineering.py` | Tách cờ `is_hypotensive` khỏi Normal; bổ sung preset `engineered_extended` (`age×chol`, `age×bmi`, `map×chol`, `risk_score`, `obesity_class`, `age_group`, `proportional_pp`); thêm `RobustScaler` cho họ tuyến tính trên nhánh `RAW`. | Cải thiện tách biệt rủi ro cho cả GBDT và Linear/MLP; khắc phục hiện tượng nén scale trên nhánh `RAW`. |
| **P1 — Cao nhất (Tối ưu trần hiệu năng không rò rỉ)** | `src/models/tuning.py`, `src/models/registry.py`, `configs/models.yaml`, `src/pipelines/p1_baselines.py` | Mở rộng không gian Optuna cho LGBM/XGB/CatBoost (`leaves`, `subsample`, `colsample`, regularization) giữ nguyên chung budget; bổ sung Weighted Soft-Voting Ensemble (`RF+LGBM+XGB+CatBoost`) & OOF Stacking chuẩn `model_family`. | Đẩy hiệu năng tới sát trần thực của dữ liệu sạch (kỳ vọng AUC ~0.80+ ổn định, giảm variance qua CV). |
| **P2 — Cao (Kiểm chứng dữ liệu & Pitfall)** | `configs/clean_thresholds.yaml`, `src/core/config_schema.py`, `src/data/variants.py`, `configs/pitfalls.yaml`, `src/pipelines/p2_pitfalls.py` | Thêm biến thể `CLEAN_STRICT_AHA` (ngưỡng P5) và kiểm chứng lệch nhãn P0; thêm pitfall phân cụm/tiền xử lý trước split (kiểu P4) và nhân bản nhiễu qua split (kiểu P3) vào P2. | Giải thích định lượng đầy đủ khoảng cách giữa ~0.80 AUC sạch và 0.87–0.97 AUC trong y văn. |
| **P2 — Cao (Độ tin cậy, Hiệu chỉnh & Conformal)** | `src/uncertainty/calibration.py`, `src/uncertainty/selective.py`, `src/evaluation/metrics.py`, `src/evaluation/significance.py`, `src/pipelines/p3_calibration.py`, `src/pipelines/p4_conformal.py` | Bổ sung `MCE`, `Calibration Slope/Intercept`, `Decision Curve Analysis (Net Benefit)`; kiểm định `DeLong` & `McNemar` cho P8; thêm báo cáo abstention theo mốc 10%/25%/40% & bất định ensemble variance. | Hoàn thiện lập luận C2 & hỗ trợ trực tiếp tiêu chuẩn bài báo Q3/Q4 về lâm sàng. |
| **P3 — Trung bình (Neural Ablation & C3)** | `src/models/registry.py`, `src/pipelines/p5_c3_ablations.py`, `configs/c3_experiments.yaml` | Bổ sung nhánh Ablation từng nhóm đặc trưng (như P5) và thử nghiệm có kiểm soát kiến trúc MLP tiêm nhiễu Gaussian / Residual Decomposition (kiểu P7/P3) như đối chứng trung thực với GBDT. | Đáp ứng chặt chẽ mục tiêu C3 với bảng ablation toàn diện. |
| **P3 — Trung bình (Trực quan hóa, SHAP & Paper)** | `src/explainability/shap_analysis.py`, `src/reporting/plots.py`, `src/reporting/tables.py`, `src/pipelines/p0_audit.py`, `p7_explainability.py`, `p8_paper_assets.py` | Bổ sung Heatmap `chol×age`, biểu đồ Hypotension vs Normal BP, Decision Curve plot, SHAP Beeswarm + Dependence + Waterfall ca bệnh cụ thể, và bảng LaTeX Ablation/Calibration mới. | Nâng chất lượng trình bày hình ảnh và bảng biểu đạt chuẩn xuất bản tạp chí. |
| **Bắt buộc đi kèm mọi thay đổi** | `tests/test_features.py`, `tests/test_models_and_tuning.py`, `tests/test_no_leakage.py`, `tests/test_metrics.py`, `tests/test_cli_smoke.py` | Unit test kiểm tra không sinh `NaN`/`inf` ở các đặc trưng tương tác mới, `RobustScaler` & Ensemble/Stacking fit hoàn toàn trong fold train không rò rỉ, kiểm tra đúng `MCE`/Slope/DeLong/McNemar, và smoke test CLI end-to-end. | Giữ vững `make lint`, `make typecheck`, `make test` xanh 100% sau mỗi đợt nâng cấp. |
