# Báo cáo Code Review & Hướng dẫn Refactor Toàn diện Dự án `cvd-risk-prediction-benchmark`

> **Phạm vi đánh giá:** Toàn bộ cấu trúc thư mục, cấu hình YAML, mã nguồn (`src/`), kiểm thử (`tests/`), tài liệu (`docs/`, `README.md`), quản lý gói (`pyproject.toml`, `requirements.txt`, `Makefile`), và mức độ tuân thủ quy chuẩn nghiên cứu trong [`AGENTS.md`](../AGENTS.md).

---

## 1. Tóm tắt Hiện trạng Dự án (Executive Summary)

### 1.1. Điểm mạnh hiện có
- **Phase P0 đã hoàn chỉnh và có tính tái lập tốt:** Pipeline `p0` (`python -m src.cli p0`) tạo ra [`docs/DATA_CARD.md`](DATA_CARD.md), các file kết quả tại `results/p0_audit/`, manifest chia tập holdout 85/15 không rò rỉ tại `results/p0_audit/split_manifest.json`, và hình ảnh 300 dpi tại `figures/p0/`.
- **Chiến lược chống rò rỉ dữ liệu ở P0 chuẩn xác:** `src/data/splitter.py` nhóm theo 64-bit hash của 11 feature đầu vào (`RAW_HASH_COLUMNS`) trước khi chia `StratifiedShuffleSplit` và `StratifiedKFold`, đảm bảo 41 dòng trùng vector đặc trưng (bao gồm 17 cặp mâu thuẫn nhãn) không bao giờ nằm vắt qua ranh giới `dev`/`test` hay `train`/`val`.
- **Chất lượng code tĩnh (lint/type) tốt:** Khi chạy kiểm tra thực tế trên repo:
  - `make lint` (`ruff check` + `ruff format --check` trên `src` và `tests`): **Pass (0 lỗi, 36 files chuẩn format)**.
  - `make typecheck` (`mypy src` với `disallow_untyped_defs = true`): **Pass (0 lỗi trên 29 source files)**.

### 1.2. Các vấn đề cốt lõi cần Refactor
1. **Bộ test hiện tại đang FAIL:** `make test` trả về `1 failed, 15 passed` tại `tests/test_metrics.py::test_ece_detects_miscalibration`.
2. **Vi phạm quy tắc Git/Data của `AGENTS.md`:** Dữ liệu thô (`dataset/cardio_train.csv`) và 7 file PDF (`references/*.pdf`) đang bị commit trong Git (`git ls-files`), đồng thời bị trùng lặp thư mục `data/` vs `dataset/`.
3. **Nhiều module P1/P3/P4/C3 viết dở dang, tách rời khỏi hệ thống:** Các file mới thêm (`configs/models.yaml`, `configs/conformal.yaml`, `src/calibration/`, `src/conformal/`, `src/evaluation/`, `src/models/`, `src/noise/`) đang ở trạng thái untracked (`??`), chưa được nối vào `src/cli.py`, chưa đọc cấu hình từ YAML, và chứa một số lỗi logic nghiêm trọng (sẽ làm sai kết quả hoặc crash khi chạy thật).
4. **Thiếu tầng điều phối (Pipelines) & các Phase P1–P8:** Chưa có pipeline cho P1 (benchmark + đo thời gian), P2 (pitfall audit), P3 (calibration runner), P4 (MAPIE cross-check + selective prediction), P5 (C3 ablations), P6 (subgroup fairness), P7 (SHAP), P8 (LaTeX tables + Model Card).
5. **Trộn lẫn trách nhiệm giữa các tầng:** Logic tính toán dữ liệu, điều phối phase, render Markdown, và cấu hình đang bị trộn lẫn (ví dụ `src/data/audit.py` làm cả P0 orchestration lẫn gọi plotting; `src/data/card.py` nằm trong `src/data/` thay vì `src/reporting/`; `src/features/engineering.py` chứa logic đánh giá subgroup).

### 1.3. Ma trận Trạng thái theo `AGENTS.md`

| Phase / Mục tiêu | Trạng thái hiện tại | Khoảng trống chính |
|---|---|---|
| **P0** (Setup, EDA, Data Audit, Holdout Lock) | Hoàn thành (90%) | Hardcode số liệu trong `card.py` & `plots.py`; tách orchestration khỏi `data/` |
| **P1** (7 Baselines + timing + metrics) | Mới có factory (30%) | Chưa có runner, chưa đo `train_time`/`infer_time`, chưa nối `configs/models.yaml` |
| **P2** (Pitfall Audit — leaky pipelines) | Chưa có (0%) | Thiếu hoàn toàn module tái lập 5 pitfall phổ biến |
| **P3** (Calibration + Reliability diagrams) | Mới có 4 class (40%) | Lỗi bounds `BetaCalibrator`, thiếu check fit `TemperatureCalibrator`, thiếu runner/plots |
| **P4** (Conformal + Mondrian + MAPIE + Abstain) | Có skeleton lỗi (35%) | Lỗi `y_true` trong `mondrian.py`, công thức APS, chưa cross-check `mapie`, thiếu selective prediction |
| **P5 / C3** (Monotonic GBDT, Confident Learning, Ablation) | Có skeleton lỗi (25%) | Monotonic constraints bị gãy vì OneHotEncoder, chưa có ablation runner & paired tests |
| **P6** (Subgroup fairness & calibration) | Chưa có (10%) | Mới có `assign_subgroup_labels`, thiếu equalized-odds gap & coverage-fairness trade-off |
| **P7** (SHAP explainability & stability) | Chưa có (0%) | `shap` đã cài nhưng chưa import ở bất kỳ file nào |
| **P8** (Paper assets, LaTeX, Model Card, `make all`) | Chưa có (5%) | Mới có `related_work_TEMPLATE.csv`, thiếu LaTeX exporter, Model Card, `make all` |

---

## 2. Code Review Chi tiết: Bugs & Vấn đề Kiến trúc

### Mức độ CRITICAL (Sửa ngay — gây crash hoặc sai kết quả thực nghiệm)

#### C1. `src/conformal/mondrian.py` — Dùng chung `y_true` cho cả Calibration và Test (`L24–L76`)
- **Hiện trạng:** Hàm `mondrian_conformal(...)` chỉ nhận **một** tham số `y_true`:
  - `L39` và `L48`: dùng `y_true` cùng `y_prob_cal` để tính conformal quantile `q_hat`.
  - `L68` và `L75`: dùng lại chính `y_true` đó để chấm điểm `evaluate_prediction_sets(y_true, prediction_sets)` trên `y_prob_test`.
- **Hậu quả:** Khi kích thước tập calibration khác tập test (`len(y_prob_cal) != len(y_prob_test)`), hàm sẽ crash `IndexError`. Nếu vô tình cùng kích thước, hàm sẽ chấm prediction set của tập test so với nhãn của tập calibration (lỗi im lặng cực kỳ nguy hiểm).
- **Cách sửa:** Tách rõ hai tham số `y_cal` và `y_test` (hoặc tốt hơn: tách thành class/hàm `fit_mondrian_quantiles(y_cal, y_prob_cal, groups_cal, ...)` và `predict_mondrian_sets(y_prob_test, groups_test, ...)`). Đồng thời thay vòng lặp `for i in range(n)` gọi `conformal_predict_sets(y_prob_test[i:i+1])` bằng xử lý vector hóa theo mảng `q_hat_test`.

#### C2. `src/models/baselines.py` + `configs/models.yaml` — One-Hot Encoding vô hiệu hóa Monotonic Constraints (`L124–L147`)
- **Hiện trạng:**
  - `configs/models.yaml` (`L36–L44`) khai báo monotonic tăng (`+1`) cho `cholesterol` và `gluc`.
  - Nhưng `build_monotonic_gbdt()` (`L144`) lại gắn `build_preprocessing_pipeline(feature_set="engineered")` có mặc định `one_hot_categorical=True`.
  - `OneHotEncoder` biến `cholesterol` thành `cholesterol_1`, `cholesterol_2`, `cholesterol_3` và `gluc` thành `gluc_1`, `gluc_2`, `gluc_3`.
  - Kết quả tại `L139`: `"cholesterol" in up` và `"gluc" in up` **luôn False**, dẫn đến ràng buộc đơn điệu bị đặt thành `0` một cách âm thầm!
- **Hậu quả:** Mô hình C3-A (Monotonic GBDT) không hề áp dụng ràng buộc đơn điệu lên cholesterol và glucose như thiết kế nghiên cứu; đồng thời áp `StandardScaler` + `OneHotEncoder` lên tree/GBDT models là không cần thiết và làm giảm khả năng giải thích.
- **Cách sửa:** Trong `src/features/engineering.py`, hỗ trợ hai preset tiền xử lý tách biệt:
  - `model_family="linear"` (cho LogisticRegression, MLP): `StandardScaler` + `OneHotEncoder`.
  - `model_family="tree"` (cho RF, ExtraTrees, XGBoost, LightGBM, CatBoost, Monotonic GBDT): giữ nguyên biến liên tục và các biến thứ bậc `cholesterol`, `gluc`, `bp_stage` dạng số nguyên (`passthrough`), chỉ encode nếu cần. Ngoài ra, thêm unit test assert vector `monotone_constraints` chứa đúng số lượng `+1` và `-1` khớp với config.

#### C3. `src/conformal/split_conformal.py` — Công thức APS cố định `- 0.5 * p` gây tập rỗng ở mẫu tự tin cao (`L49–L85`)
- **Hiện trạng:** `_aps_scores()` (`L60`) và `conformal_predict_sets()` (`L81`) dùng `cumulative - 0.5 * y_prob`.
- **Phân tích lỗi toán học:** Với rank 0 (nhãn có xác suất cao nhất $p_{\max}$), `cumulative[0] = p_max`, suy ra score là $0.5 \cdot p_{\max}$. Nghĩa là điểm dữ liệu càng tự tin ($p_{\max} = 0.99 \Rightarrow \text{score} = 0.495$) lại có nonconformity score **lớn hơn** điểm kém tự tin ($p_{\max} = 0.55 \Rightarrow \text{score} = 0.275$). Nếu $q_{\text{hat}} = 0.45$, các mẫu có $p_{\max} = 0.99$ sẽ bị loại khỏi tập dự đoán thành **tập rỗng `{}`**!
- **Hậu quả:** Tập dự đoán rỗng xảy ra ngay tại những ca bệnh nhân rõ ràng nhất; kết quả sẽ không khớp khi đối chiếu với `MAPIE` (vốn dùng ngẫu nhiên $U \sim \text{Uniform}(0, 1)$ hoặc không ngẫu nhiên theo Romano et al., 2020 và hỗ trợ `disallow_empty_sets` / `include_last_label`).
- **Cách sửa:**
  - Triển khai APS chuẩn theo Romano et al. (2020): `score = cum_before + u * p_y` với chế độ `randomized=True` ($u \sim \text{Uniform}(0,1)$ có `rng`) hoặc `randomized=False` ($u = 0$ bảo toàn rank 0 không bao giờ rỗng, hoặc $u = 1$ bảo thủ).
  - Thêm thống kê `empty_rate` và `doubleton_rate` (ngoài `singleton_rate`) trong `evaluate_prediction_sets()`.
  - Bổ sung module/test đối chiếu trực tiếp kết quả `calibrate_quantile` & prediction sets với `mapie` (`1.6.0`).

#### C4. `tests/test_metrics.py` — Test đang FAIL do hiểu nhầm logic ECE (`L21–L26`)
- **Hiện trạng:** `y_prob = np.where(y_true == 1, 0.99, 0.01)` rồi assert `expected_calibration_error(...) > 0.4`.
- **Nguyên nhân:** Xác suất `0.99` khi `y=1` và `0.01` khi `y=0` thực chất là mô hình có độ chính xác 100% và **được hiệu chỉnh rất tốt** (ECE thực tế đo được là `0.00946 ≈ 0.01`).
- **Cách sửa:** Đảo ngược hoặc gán xác suất lệch thực tế (ví dụ `y_prob = np.where(y_true == 1, 0.01, 0.99)` cho ECE ≈ `0.98`, hoặc `np.full_like(y_true, 0.95)` trên nhãn cân bằng cho ECE ≈ `0.45`).

#### C5. Vi phạm quy tắc quản lý dữ liệu & Git (`dataset/` & `references/`)
- **Hiện trạng:** `git ls-files` cho thấy `dataset/cardio_train.csv` và 7 file `references/*.pdf` đang nằm trong Git commit `878df7f`. Đồng thời tồn tại cả `data/download.sh` lẫn `dataset/cardio_train.csv`.
- **Vi phạm:** `AGENTS.md` quy định rõ: `data/ (download script only, no raw data committed)`. Ngoài ra `.gitignore` (`L15–L19`) có ghi chú `# Raw / large data & reference PDFs` nhưng lại chỉ ignore `data/**/*.csv`, bỏ sót `dataset/` và `references/*.pdf`.
- **Cách sửa:**
  1. Hợp nhất về một thư mục `data/` duy nhất (xóa `dataset/` sau khi chuyển file local vào `data/cardio_train.csv` hoặc symlink).
  2. Gỡ `dataset/cardio_train.csv` và `references/*.pdf` khỏi Git index (`git rm --cached`), cập nhật `.gitignore` chặn `data/*.csv`, `dataset/`, `references/*.pdf` (giữ `!data/download.sh`).
  3. Cập nhật `configs/base.yaml` (`candidate_paths`) và `src/data/loader.py` cho đồng bộ.

---

### Mức độ HIGH (Ảnh hưởng tính tái lập, tính đúng đắn pipeline & khả năng mở rộng P1–P8)

#### H1. `src/models/tuning.py` — Rò rỉ Inner CV, không deterministic & gãy contract tham số (`L19–L89`)
- **4 lỗi trong cùng 1 file:**
  1. **Rò rỉ Inner CV (`L75–L77`):** Dùng `StratifiedKFold` chuẩn thay vì nhóm theo 11-feature hash như `generate_repeated_cv_splits`. Do dữ liệu có 41 dòng trùng feature (17 cặp lệch nhãn), inner CV sẽ bị rò rỉ giữa train/val nội bộ.
  2. **Không cố định seed cho Optuna (`L82`):** `optuna.create_study(direction=direction)` thiếu `sampler=optuna.samplers.TPESampler(seed=inner_seed)`. Chạy lại hai lần sẽ cho kết quả tuning khác nhau.
  3. **Tên tham số `best_params` không dùng lại được (`L34`, `L39`, `L86`):** `build_search_space` đặt tên Optuna param là `"lr"` và `"hidden_layer_sizes": "64_32"`, trong khi dict trả về map sang `"clf__learning_rate"` và `(64, 32)`. Nhưng `tune_model` lại trả về `study.best_params` thô (`{"lr": ..., "hidden_layer_sizes": "64_32"}`), không thể gọi `estimator.set_params(**best_params)`!
  4. **Import private helper & cứng nhắc (`L67`, `L78`):** `from src.models.baselines import _wrap` nằm bên trong hàm; hardcode `scoring="roc_auc"`; không nhận `inner_seeds` từ `configs/models.yaml`.
- **Cách sửa:** Tạo hàm ánh xạ `resolve_best_params(model_name, study.best_params)` trả về đúng dict tham số cho sklearn/GBDT; dùng `GroupStratifiedKFold` (hash-grouped) cho inner CV; truyền `TPESampler(seed=inner_seed)`; đọc `metric`, `n_trials`, `inner_folds`, `inner_seeds` trực tiếp từ config.

#### H2. `src/data/splitter.py` — Thiếu Group-Safe Train/Calibration Split & kiểm tra toàn vẹn (`L173–L205`)
- **Hiện trạng:** `configs/base.yaml`, `configs/models.yaml`, và `configs/conformal.yaml` đều quy định `cal_fraction_within_train: 0.25`, nhưng `src/data/splitter.py` **chưa có hàm** tách `train_fold` thành `(fit_df, cal_df)` theo feature-hash group! Nếu các phase P3/P4 dùng `train_test_split` thông thường sẽ gây rò rỉ giữa model training và calibration/conformal.
- **Ngoài ra:** `apply_holdout_split()` (`L173–L182`) không kiểm tra xem có ID nào bị rơi mất hoặc sai lệch số lượng không (`len(dev_df) + len(test_df) == len(df_variant)`).
- **Cách sửa:** Bổ sung `split_train_calibration_grouped(df_train, cal_fraction=0.25, seed=...)` dùng `compute_feature_hashes` + `StratifiedShuffleSplit` tương tự holdout split; thêm assertion vào `apply_holdout_split()`.

#### H3. `src/calibration/methods.py` — Ràng buộc tham số & chuẩn hóa đầu vào (`L92–L158`)
- **`BetaCalibrator.fit()` (`L147`):** Tối ưu L-BFGS-B không có `bounds`. Theo Kull et al. (2017), cần `bounds=[(0.0, None), (0.0, None), (None, None)]` để đảm bảo $a \ge 0, b \ge 0$, tránh hàm hiệu chỉnh bị nghịch biến (lật ngược xác suất).
- **`TemperatureCalibrator` (`L114–L123`):** `predict_proba()` không kiểm tra xem `fit()` đã được gọi chưa (khác 3 class còn lại đều raise `RuntimeError`); `bounds=(-2.0, 2.0)` hơi hẹp; nên dùng `scipy.special.expit` để tránh overflow warning ở `np.exp(-logits)`.
- **Không đồng nhất shape xác suất toàn dự án:**
  - `src/calibration/methods.py` và `src/evaluation/metrics.py` dùng mảng 1D `y_prob` (shape `(N,)`).
  - `src/conformal/split_conformal.py` và `src/noise/confident_learning.py` dùng mảng 2D `y_prob` (shape `(N, 2)`).
  - **Khuyến nghị:** Định nghĩa helper `ensure_prob_1d()` và `ensure_prob_2d()` tại `src/utils/validation.py` (hoặc `src/core/types.py`) để tất cả các tầng chuyển đổi nhất quán, tránh `IndexError` khi ghép pipeline P1 $\rightarrow$ P3 $\rightarrow$ P4.

#### H4. `src/noise/confident_learning.py` — Sai lệch định nghĩa ngưỡng & chưa tích hợp OOF (`L31–L64`)
- **Hiện trạng:** `confident_learning_mask()` (`L46–L48`) tính ngưỡng tự tin $t_c$ trên tập các mẫu **được dự đoán** là lớp $c$ (`predicted == c`), trong khi công thức chuẩn của Northcutt et al. (2021) tính trung bình xác suất trên các mẫu **có nhãn gốc** là lớp $c$ (`labels == c`).
- **Thiếu tích hợp:** Chưa có hàm sinh out-of-fold probabilities theo feature-hash group (chỉ chạy trên `train_fit` fold, tuyệt đối không chạm `cal`/`val`/`test`), và `noise_robust_weights()` đang hardcode trọng số `0.1` thay vì lấy từ config.

#### H5. Phân mảnh và trùng lặp cấu hình YAML (`configs/*.yaml`)
- **Hiện trạng:**
  - `random_seed: 42` lặp lại ở `base.yaml`, `models.yaml`, `conformal.yaml`.
  - `n_folds: 5`, `seeds: [42, 101, 202, 303, 404]`, `cal_fraction_within_train: 0.25` lặp lại y hệt ở cả `base.yaml` và `models.yaml` (và `conformal.yaml`).
  - Các module (`baselines.py`, `plots.py`, `engineering.py`, `variants.py`) hầu hết **không đọc config** mà dùng giá trị hardcode.
- **Cách sửa:** Gom toàn bộ thiết lập dùng chung (`project`, `data`, `splits`, `subgroups`, `outputs`) vào `configs/base.yaml` làm Single Source of Truth. Các file con (`clean_thresholds.yaml`, `models.yaml`, `conformal.yaml`, `experiments.yaml`) chỉ chứa tham số riêng của domain đó, và được load thông qua dataclass/schema thống nhất (`BenchmarkConfig`).

---

### Mức độ MEDIUM (Kỹ thuật sạch, bảo trì & tính nhất quán tài liệu)

1. **Hardcode số liệu thực nghiệm trong `src/data/card.py` & `src/reporting/plots.py`:**
   - `src/data/card.py` (`L61`): Hardcode chuỗi ``"`50.03%` negative (`35,021`) vs. `49.97%` positive (`34,979`)."`` thay vì tính từ `anomaly_summary`.
   - `src/data/card.py` (`L98–L105`) và `src/data/variants.py` (`L162–L168`): Hardcode các khoảng `[70, 240]`, `[40, 150]`, `[120, 220]`, `[30, 200]` thay vì truyền `CleanThresholds`.
   - `src/reporting/plots.py` (`L45`): Hardcode tiêu đề `"Decomposition of ap_hi < ap_lo Rows (n=1,234)"`, trong khi tổng 4 cột được vẽ (`921 + 176 + 100 + 7`) chỉ bằng `1,204` (thiếu nhóm `other` gồm 30 dòng, khiến biểu đồ không khớp tiêu đề).
   - `src/reporting/plots.py` (`L76`): Hardcode `["<45", "45-54", "55+"]` thay vì lấy `age_labels` từ config.
2. **Đặt nhầm vị trí module (Misplaced Concerns):**
   - `src/data/card.py` là module render Markdown report, nên chuyển sang `src/reporting/data_card.py`.
   - `src/data/audit.py` đang gộp cả **logic thống kê audit** lẫn **điều phối P0 pipeline** (gọi loader, splitter, plots, card). Nên tách phần điều phối sang `src/pipelines/p0_audit.py`.
   - `assign_subgroup_labels()` trong `src/features/engineering.py` phục vụ đánh giá công bằng/hiệu chỉnh nhóm (P3/P4/P6), không phải feature đưa vào mô hình — nên tách sang `src/evaluation/subgroups.py` (hoặc `src/data/subgroups.py`).
   - Hằng số `365.25` lặp lại ở `src/data/variants.py` (`DAYS_PER_YEAR`) và `src/features/engineering.py` (`L98`, `L175`).
3. **Cảnh báo `UserWarning` từ `OneHotEncoder` trong `src/features/engineering.py`:**
   - `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` phát sinh warning khi chạy `pytest` (`test_preprocessing_pipeline_fit_transform`). Nguyên nhân là khi `n_train=2` chỉ có 2 giá trị, đến `val` gặp giá trị thứ 3 chưa thấy, kết hợp `drop="if_binary"` gây warning. Nên khai báo tường minh `categories` hoặc dùng `OrdinalEncoder` cho biến thứ bậc khi cần.
4. **Thiếu `train_time_s` và `infer_time_s`:** `AGENTS.md` (P1) yêu cầu ghi nhận `train/infer time` cho mọi mô hình, hiện chưa có timer wrapper nào trong `src/evaluation/` hoặc `src/models/`.
5. **Provenance & Seeding (`src/utils/io.py`, `src/utils/seeding.py`):**
   - `save_json_with_provenance()` ghi `git_hash` nhưng không ghi `git_dirty: bool` (`git status --porcelain`), có thể gây hiểu nhầm khi chạy code chưa commit.
   - `set_global_seed()` gán `os.environ["PYTHONHASHSEED"]` sau khi Python đã khởi động (không có tác dụng với process hiện tại, chỉ có tác dụng với subprocess con).
6. **`docs/ARCHITECTURE.md` trống rỗng:** Hiện chỉ có 1 dòng ghi chú (`"Read all the papers in the project's 'references' folder..."`), dù `README.md` dẫn liên kết tới nó như tài liệu kiến trúc cho P1–P8.
7. **`Makefile` & `pyproject.toml` chưa đồng bộ:**
   - `Makefile` dùng `uv pip install -r requirements.txt` thay vì `uv sync --frozen` (bỏ qua `uv.lock` và `[dependency-groups] dev` trong `pyproject.toml`).
   - `pyproject.toml` thiếu `[project.scripts]` (`cvd-benchmark = "src.cli:main"`).
   - `requirements.txt` chứa cả `pytest`, `ruff`, `mypy` lẫn runtime packages (nên tách `requirements.txt` cho Colab/Kaggle hoặc đồng bộ từ `pyproject.toml`).

---

### Mức độ LOW / Khoảng trống Kiểm thử (Testing Gaps)
Hiện tại chỉ có 16 unit tests (trong đó 1 test đang fail). Hoàn toàn **chưa có test** cho:
- `src/calibration/methods.py` (`PlattCalibrator`, `IsotonicCalibrator`, `TemperatureCalibrator`, `BetaCalibrator`)
- `src/conformal/mondrian.py` (nếu có test đã bắt được bug `y_true`) & `APS` & parity với `MAPIE`
- `src/models/baselines.py` & `src/models/tuning.py` (đặc biệt là alignment của `monotone_constraints` và inner CV zero-leakage)
- `src/evaluation/significance.py` (`nadeau_bengio_corrected_ttest`, `wilcoxon_signed_rank_test`, `bootstrap_confidence_interval`)
- `src/cli.py` (smoke test CLI end-to-end)

---

## 3. Tổ chức lại File và Thư mục Đề xuất (Target Architecture)

### 3.1. Sơ đồ Thư mục Đề xuất

```text
Cardiovascular_Disease/
├── AGENTS.md                        # Giữ nguyên: quy chuẩn nghiên cứu & phase gates
├── LICENSE
├── Makefile                         # Mở rộng: setup, lint, typecheck, test, p0..p8, all, clean
├── pyproject.toml                   # Bổ sung [project.scripts], chuẩn hóa dependencies + dev group
├── requirements.txt                 # Export gọn cho Kaggle/Colab (runtime deps)
├── uv.lock
├── README.md                        # Cập nhật layout mới & bảng trạng thái P0–P8
├── .gitignore                       # Chặn data/*.csv, dataset/, references/*.pdf, artifacts
│
├── configs/                         # Single Source of Truth (YAML, không trùng key)
│   ├── base.yaml                    # project, data paths, splits, subgroups, outputs
│   ├── clean_thresholds.yaml        # Ngưỡng CLEAN, CLEAN_WIDE, CLEAN_REPAIR
│   ├── models.yaml                  # Danh sách model, hyperparameters, Optuna space/budget
│   ├── calibration.yaml             # [MỚI] P3: Platt, Isotonic, Temperature, Beta, n_bins
│   ├── conformal.yaml               # P4: LAC, APS, Mondrian groups, selective risk_targets
│   ├── c3_experiments.yaml          # [MỚI] P5: Monotonic constraints, Confident Learning, ablations
│   └── pitfalls.yaml                # [MỚI] P2: Danh sách 5 leaky pipelines cần audit
│
├── data/                            # Chỉ chứa script tải dữ liệu; CSV thực tế bị gitignore
│   └── download.sh                  # Hợp nhất với dataset/ (xóa thư mục dataset/)
│
├── references/                      # Tài liệu tham khảo PDF (gitignore *.pdf, chỉ giữ NOTES.md nếu cần)
│   └── NOTES.md                     # [TÙY CHỌN] Tóm tắt phương pháp & khoảng trống từ 7 PDF
│
├── docs/
│   ├── ARCHITECTURE.md              # [VIẾT LẠI] Kiến trúc phân tầng, sơ đồ luồng dữ liệu P0–P8
│   ├── DATA_CARD.md                 # Tự động sinh từ P0
│   ├── MODEL_CARD.md                # [MỚI - P8] Tự động sinh từ kết quả cuối
│   └── REFACTOR_GUIDE.md            # Tài liệu này
│
├── notebooks/
│   ├── README.md
│   └── run_benchmark_kaggle.ipynb   # [MỚI] Thin notebook gọi CLI trên Kaggle/Colab free tier
│
├── results/                         # Đầu ra JSON/CSV gắn provenance (git_hash, seed, config_hash)
│   ├── p0_audit/
│   ├── p1_baselines/
│   ├── p2_pitfalls/
│   ├── p3_calibration/
│   ├── p4_conformal/
│   ├── p5_c3_ablations/
│   ├── p6_subgroups/
│   ├── p7_explainability/
│   ├── p8_paper_tables/             # LaTeX .tex & summary CSV cho bài báo
│   └── related_work_TEMPLATE.csv    # Giữ nguyên (human-filled only)
│
├── figures/                         # Toàn bộ hình 300 dpi theo từng phase
│   ├── p0/
│   ├── p1/
│   ├── p2/
│   ├── p3/
│   ├── p4/
│   ├── p5/
│   ├── p6/
│   └── p7/
│
├── src/
│   ├── __init__.py
│   ├── cli.py                       # CLI mỏng: điều phối `p0`..`p8` và `all` tới `src/pipelines/`
│   │
│   ├── core/                        # [ĐỔI TÊN/MỞ RỘNG từ utils/] Hạ tầng dùng chung
│   │   ├── __init__.py
│   │   ├── config.py                # [MỚI] Dataclass config loader & cross-file validator
│   │   ├── constants.py             # [MỚI] DAYS_PER_YEAR, RAW_COLUMNS, GROUP_COLUMNS
│   │   ├── io.py                    # Load YAML, save JSON (thêm git_dirty), save CSV
│   │   ├── logging.py
│   │   ├── seeding.py
│   │   └── types.py                 # [MỚI] Protocol/TypedDict chung + ensure_prob_1d/2d
│   │
│   ├── data/                        # Tầng dữ liệu thuần túy (không chứa orchestration/plotting)
│   │   ├── __init__.py
│   │   ├── loader.py                # Đọc CSV, validate schema & unique ID
│   │   ├── variants.py              # RAW, CLEAN, sensitivity variants, anomaly breakdown
│   │   └── splitter.py              # Holdout lock, repeated group CV, group train/cal split [MỚI]
│   │
│   ├── features/                    # Biến đổi đặc trưng & sklearn Preprocessor
│   │   ├── __init__.py
│   │   └── engineering.py           # ClinicalFeatureEngineer + build_preprocessing_pipeline(family=...)
│   │
│   ├── models/                      # Định nghĩa mô hình & tuning (đọc từ config)
│   │   ├── __init__.py
│   │   ├── registry.py              # [ĐỔI TÊN/TÁCH từ baselines.py] Factory cho 7 baselines + monotonic GBDT
│   │   └── tuning.py                # Optuna inner CV dùng grouped CV + deterministic TPESampler
│   │
│   ├── uncertainty/                 # [GOM NHÓM] Calibration, Conformal & Selective Prediction (C2)
│   │   ├── __init__.py
│   │   ├── calibration.py           # [CHUYỂN từ calibration/methods.py] Platt, Isotonic, Temp, Beta
│   │   ├── split_conformal.py       # [CHUYỂN + SỬA] LAC, APS (Romano 2020) + MAPIE adapter
│   │   ├── mondrian.py              # [CHUYỂN + SỬA] Fit/predict tách biệt y_cal & y_test
│   │   └── selective.py             # [MỚI] Risk-coverage curves, abstain threshold, AURC
│   │
│   ├── noise/                       # [C3-B] Học chịu nhiễu nhãn
│   │   ├── __init__.py
│   │   └── confident_learning.py    # Sửa self-confidence theo labels==c + OOF fold-safe helper
│   │
│   ├── evaluation/                  # Metrics, thống kê & công bằng nhóm
│   │   ├── __init__.py
│   │   ├── metrics.py               # Classification + ECE/MCE + timed_fit_predict()
│   │   ├── significance.py          # Nadeau-Bengio t-test, Wilcoxon, bootstrap CI
│   │   └── subgroups.py             # [CHUYỂN từ features/] Subgroup labels + equalized-odds + group ECE
│   │
│   ├── explainability/              # [MỚI - P7] Giải thích mô hình
│   │   ├── __init__.py
│   │   └── shap_analysis.py         # SHAP Tree/Linear/Kernel importance, seed stability, direction check
│   │
│   ├── pipelines/                   # [MỚI] Tầng điều phối từng Phase (mỗi phase 1 module gọn)
│   │   ├── __init__.py
│   │   ├── p0_audit.py              # [CHUYỂN orchestration từ data/audit.py]
│   │   ├── p1_baselines.py          # Repeated 5-fold CV x 5 seeds (RAW vs CLEAN, raw vs eng)
│   │   ├── p2_pitfalls.py           # Tái lập 5 leaky pipelines & bảng lạm phát metric
│   │   ├── p3_calibration.py        # So sánh 4 calibrators + subgroup ECE
│   │   ├── p4_conformal.py          # LAC/APS + Mondrian + MAPIE parity + selective prediction
│   │   ├── p5_c3_ablations.py       # Monotonic GBDT + Confident Learning + significance tests
│   │   ├── p6_subgroups.py          # Equalized-odds gap & coverage-fairness trade-off
│   │   ├── p7_explainability.py     # SHAP global importance + clinical sanity check
│   │   └── p8_paper_assets.py       # Tổng hợp LaTeX tables, Model Card, final 15% test evaluation
│   │
│   └── reporting/                   # Tầng xuất báo cáo, bảng & đồ thị 300 dpi
│       ├── __init__.py
│       ├── data_card.py             # [CHUYỂN từ data/card.py] Render DATA_CARD.md (bỏ hardcode)
│       ├── model_card.py            # [MỚI - P8] Render MODEL_CARD.md
│       ├── tables.py                # [MỚI - P8] Xuất CSV & LaTeX tables (booktabs)
│       └── plots.py                 # Mở rộng hàm vẽ cho P0–P7 (300 dpi)
│
└── tests/
    ├── conftest.py
    ├── test_data_variants.py        # [ĐỔI TÊN từ test_variants.py]
    ├── test_no_leakage.py           # Mở rộng test group_train_cal_split & inner CV
    ├── test_features.py             # Mở rộng test linear vs tree preprocessing
    ├── test_models_and_tuning.py    # [MỚI] Test monotonic constraint alignment & tuning determinism
    ├── test_calibration.py          # [MỚI] Test 4 calibrators + Beta bounds
    ├── test_conformal.py            # Mở rộng test APS, Mondrian (cal != test), MAPIE parity, selective
    ├── test_noise.py                # Mở rộng test OOF confident learning
    ├── test_metrics.py              # Sửa test_ece_detects_miscalibration + test significance.py
    └── test_cli_smoke.py            # [MỚI] Smoke test CLI P0 (và mock/small fixture cho P1+)
```

### 3.2. Bảng Ánh xạ Chuyển đổi File (Old $\rightarrow$ New)

| Đường dẫn hiện tại | Hành động | Đường dẫn mới | Lý do |
|---|---|---|---|
| `dataset/cardio_train.csv` | Di chuyển & Untrack Git | `data/cardio_train.csv` (gitignored) | Tuân thủ `AGENTS.md`, loại bỏ trùng lặp `data/` vs `dataset/` |
| `references/*.pdf` | Untrack Git | `references/*.pdf` (gitignored) | Tránh file nhị phân lớn trong Git history |
| `src/utils/*` | Đổi tên & mở rộng | `src/core/*` | Thêm `config.py`, `constants.py`, `types.py` |
| `src/data/audit.py` | Tách đôi | `src/data/variants.py` + `src/pipelines/p0_audit.py` | Tách thuần logic dữ liệu khỏi orchestration |
| `src/data/card.py` | Di chuyển & bỏ hardcode | `src/reporting/data_card.py` | Báo cáo Markdown thuộc tầng `reporting/` |
| `src/features/engineering.py` (`assign_subgroup_labels`) | Tách hàm | `src/evaluation/subgroups.py` | Phân nhóm đánh giá không phải feature transformer |
| `src/models/baselines.py` | Đổi tên & refactor | `src/models/registry.py` | Hỗ trợ factory nhận config + tách tree/linear prep |
| `src/calibration/methods.py` | Di chuyển | `src/uncertainty/calibration.py` | Gom toàn bộ UQ (C2) vào 1 package gắn kết |
| `src/conformal/*.py` | Di chuyển & sửa bugs | `src/uncertainty/{split_conformal,mondrian}.py` | Sửa bug `y_true`, APS, thêm MAPIE cross-check |
| `tests/test_variants.py` | Đổi tên (tùy chọn) | `tests/test_data_variants.py` | Đặt tên nhất quán với module |

---

## 4. Hướng dẫn Refactor Chi tiết theo Từng Wave

Để đảm bảo an toàn và dễ review theo đúng tinh thần *"Small commits, type hints, logging, fixed seeds"* trong `AGENTS.md`, hãy thực hiện tuần tự 5 Wave sau:

---

### Wave 0: Vệ sinh Git, Cấu trúc Thư mục Dữ liệu & Packaging

**Mục tiêu:** Đưa repo về trạng thái sạch, không lưu raw CSV / PDF trong Git, đồng bộ công cụ cài đặt.

1. **Hợp nhất `dataset/` vào `data/` và sửa `.gitignore`:**
   - Di chuyển `dataset/cardio_train.csv` $\rightarrow$ `data/cardio_train.csv`, xóa thư mục `dataset/`.
   - Gỡ file dữ liệu và PDF khỏi Git index (giữ file trên ổ đĩa):
     ```bash
     git rm -r --cached dataset/
     git rm --cached references/*.pdf
     ```
   - Cập nhật `.gitignore` bổ sung:
     ```gitignore
     dataset/
     data/*.csv
     references/*.pdf
     ```
   - Sửa `configs/base.yaml` (`data.candidate_paths`) và `src/data/loader.py` (`resolve_data_path`) bỏ `dataset/cardio_train.csv`, chỉ giữ `data/cardio_train.csv` và `/kaggle/input/*/cardio_train.csv`.
2. **Đồng bộ `pyproject.toml`, `requirements.txt`, `Makefile`:**
   - Thêm vào `pyproject.toml`:
     ```toml
     [project.scripts]
     cvd-benchmark = "src.cli:main"
     ```
   - Đổi `Makefile` target `setup` sang dùng `uv sync --frozen` (hoặc `uv sync --all-groups`) để `uv.lock` phát huy đúng tác dụng; giữ `requirements.txt` cho môi trường Colab/Kaggle (`pip install -r requirements.txt`).
   - Đặt `PYTHONHASHSEED ?= 42` trực tiếp trong `Makefile` khi chạy lệnh `python`.

**Checklist nghiệm thu Wave 0:**
- `git status` không còn track `*.csv` thô hay `*.pdf`.
- `make lint && make typecheck` vẫn pass.

---

### Wave 1: Chuẩn hóa `configs/` & `src/core/` (Config Schema, Constants, Types)

**Mục tiêu:** Xóa bỏ trùng lặp cấu hình YAML, chuẩn hóa shape xác suất, nâng cấp provenance.

1. **Loại bỏ key trùng lặp trong `configs/*.yaml`:**
   - Giữ `project.random_seed`, `splits` (`test_size`, `n_folds`, `seeds`, `cal_fraction_within_train`, `manifest_path`), `subgroups`, `outputs` duy nhất tại `configs/base.yaml`.
   - Xóa các khối `project.random_seed`, `evaluation.n_folds`, `evaluation.seeds`, `cal_fraction_within_train` bị lặp trong `configs/models.yaml` và `configs/conformal.yaml`.
   - Bổ sung `configs/calibration.yaml`, `configs/pitfalls.yaml`, `configs/c3_experiments.yaml` (tách phần `monotonic_constraints` và `label_noise` ra khỏi `models.yaml` để tách bạch P1 vs P5).
2. **Tạo `src/core/config.py`, `src/core/constants.py`, `src/core/types.py`:**
   - `constants.py`: chứa `DAYS_PER_YEAR = 365.25`, `RAW_FEATURE_COLUMNS`, `TARGET_COL = "cardio"`, `ID_COL = "id"`.
   - `config.py`: các `@dataclass(frozen=True)` (`BaseConfig`, `SplitConfig`, `CleanThresholds`, `ModelsConfig`, `ConformalConfig`) có hàm `load_benchmark_config(...)` kiểm tra hợp lệ ngay khi khởi chạy.
   - `types.py`: định nghĩa `FeatureSetType`, `ModelFamily = Literal["linear", "tree"]`, và helper chuyển đổi xác suất:
     ```python
     def to_positive_probs(y_prob: NDArray[np.float64]) -> NDArray[np.float64]: ...
     def to_binary_prob_matrix(y_prob: NDArray[np.float64]) -> NDArray[np.float64]: ...
     ```
3. **Nâng cấp `src/core/io.py` (từ `src/utils/io.py`):**
   - Bổ sung `is_git_dirty()` vào `provenance` của `save_json_with_provenance()` để biết kết quả có chạy trên code chưa commit hay không.
4. **Cập nhật `src/core/seeding.py`:**
   - Giữ `random.seed` và `np.random.seed`; bỏ kỳ vọng sai rằng gán `os.environ["PYTHONHASHSEED"]` có tác dụng lên process đang chạy (hoặc ghi log cảnh báo nếu `PYTHONHASHSEED` chưa khớp ở env lúc boot).

**Checklist nghiệm thu Wave 1:**
- Không có key cấu hình nào bị khai báo ở 2 file YAML trở lên.
- Mọi module đều import hằng số từ `src.core.constants`.

---

### Wave 2: Refactor Tầng `src/data/` & `src/features/`

**Mục tiêu:** Đảm bảo tầng data/features thuần túy, không chứa orchestration hay hardcode, và bổ sung group-safe calibration split.

1. **Nâng cấp `src/data/loader.py`:**
   - Kiểm tra thêm tính duy nhất của cột `id` (`if df["id"].duplicated().any(): raise ValueError(...)`).
   - Đọc `candidate_paths` và `kaggle_glob` từ `configs/base.yaml` thay vì chỉ dùng default cứng.
2. **Nâng cấp `src/data/variants.py`:**
   - `compute_anomaly_breakdown(df_original, thresholds: CleanThresholds | None = None)`: nhận `CleanThresholds` thay vì hardcode `[70, 240]`, `[40, 150]`, `[120, 220]`, `[30, 200]`.
   - Trong `ap_hi_lt_ap_lo_breakdown`, bổ sung khóa `"other_ap_hi_lt_ap_lo"` (hoặc phân loại loại trừ lẫn nhau) để tổng các phần tử khớp đúng `ap_hi_lt_ap_lo_total = 1234`.
   - Lưu rõ trong hàm rằng `RAW` và `CLEAN` được giữ song song.
3. **Nâng cấp `src/data/splitter.py`:**
   - Thêm hàm bắt buộc cho P3/P4:
     ```python
     def split_train_calibration_grouped(
         df_train: pd.DataFrame,
         *,
         cal_fraction: float = 0.25,
         seed: int = 42,
     ) -> tuple[pd.DataFrame, pd.DataFrame]:
     ```
     Nhóm theo `compute_feature_hashes(df_train)` trước khi chia bằng `StratifiedShuffleSplit` (cùng nguyên lý với `create_locked_holdout_split`), kèm assertion không trùng hash giữa `fit` và `cal`.
   - Trong `apply_holdout_split()`: kiểm tra không thất thoát dòng (`len(dev_df) + len(test_df) == len(df_variant)` hoặc cảnh báo/raise khi có ID lạ).
   - Chuẩn hóa `_build_group_strata()`: ghi rõ quy tắc xử lý nhóm mâu thuẫn nhãn (17 cặp `mean == 0.5`).
4. **Refactor `src/features/engineering.py`:**
   - Thêm tham số `model_family: Literal["linear", "tree"] = "linear"` cho `build_preprocessing_pipeline(...)`:
     - `"linear"`: `StandardScaler` cho biến liên tục + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` (không dùng `drop="if_binary"` chung với `handle_unknown="ignore"` để hết `UserWarning`, hoặc chỉ định `categories` tường minh).
     - `"tree"`: `"passthrough"` cho tất cả biến liên tục **và** biến thứ bậc (`cholesterol`, `gluc`, `bp_stage`), giữ nguyên tên cột `cholesterol`, `gluc`, `bp_stage` để Monotonic GBDT map đúng 1-1!
   - Di chuyển `assign_subgroup_labels()` sang `src/evaluation/subgroups.py`.
5. **Tách `src/data/audit.py` và `src/data/card.py`:**
   - Chuyển phần tính toán thuần (`compute_numeric_summary`, `compute_sensitivity_table`) vào `src/data/variants.py` (hoặc `src/data/audit_metrics.py`).
   - Chuyển `src/data/card.py` sang `src/reporting/data_card.py` và **xóa hardcode** `50.03% / 35,021` ở dòng 61 (tính động từ `df_original` truyền vào `anomaly_summary`).
   - Chuyển `run_p0_audit()` sang `src/pipelines/p0_audit.py`.

**Checklist nghiệm thu Wave 2:**
- `test_no_leakage.py` bao phủ thêm `split_train_calibration_grouped`.
- `pytest` chạy không còn `UserWarning` từ `OneHotEncoder`.
- `DATA_CARD.md` sinh lại giống hệt số liệu kiểm chứng nhưng không có bất kỳ hằng số hardcode nào.

---

### Wave 3: Sửa Bugs & Hoàn thiện Core ML (`models`, `uncertainty`, `noise`, `evaluation`)

**Mục tiêu:** Khắc phục toàn bộ lỗi Critical/High ở các module P1, P3, P4, P5.

1. **Sửa `src/models/registry.py` (từ `baselines.py`) & `src/models/tuning.py`:**
   - Cho `registry.py` nhận cấu hình `ModelsConfig` (chỉ build model có `enabled: true`) và gắn đúng `model_family="linear"` cho `logistic_regression`, `mlp`; `model_family="tree"` cho `random_forest`, `extra_trees`, `xgboost`, `lightgbm`, `catboost`, và `monotonic_lightgbm`.
   - Sửa `build_monotonic_gbdt()` dùng `model_family="tree"` để giữ nguyên cột `cholesterol` và `gluc`. Thêm unit test kiểm tra `clf.monotone_constraints` thực sự có `+1` tại đúng chỉ mục của `cholesterol` và `gluc`!
   - Thêm hàm đo thời gian `fit_and_predict_timed(pipeline, X_train, y_train, X_eval, sample_weight=None)` trả về `(y_prob, train_time_s, infer_time_s)` đáp ứng yêu cầu P1.
   - Sửa `tune_model()` trong `tuning.py`:
     - Nhận `df_train` đầy đủ (hoặc `groups`) để inner CV chạy **feature-hash-grouped** `StratifiedKFold` (zero leakage).
     - Dùng `optuna.samplers.TPESampler(seed=inner_seed)`.
     - Trả về `best_clf_params` đã giải mã sẵn (ví dụ `"learning_rate"`, `"hidden_layer_sizes": (64, 32)`) để truyền thẳng được vào `estimator.set_params(**best_clf_params)`.
2. **Sửa `src/uncertainty/calibration.py` (từ `calibration/methods.py`):**
   - Trong `BetaCalibrator.fit()`: thêm `bounds=[(0.0, None), (0.0, None), (None, None)]` vào `optimize.minimize(..., method="L-BFGS-B", bounds=...)`.
   - Trong `TemperatureCalibrator`: thêm cờ `self._fitted: bool = False` và raise `RuntimeError` nếu `predict_proba` được gọi trước `fit`; dùng `scipy.special.expit`.
   - Dùng `to_positive_probs()` chuẩn hóa đầu vào 1D/2D.
3. **Sửa `src/uncertainty/split_conformal.py` & `src/uncertainty/mondrian.py`:**
   - Trong `split_conformal.py`:
     - Chuẩn hóa APS theo Romano et al. (2020) với tham số `randomized: bool = False`, `seed: int = 42`, `allow_empty: bool = False` (khi `randomized=False`, dùng $u = 0$ tức `cum - p` nếu không muốn tập rỗng hoặc cho cấu hình tường minh).
     - Thêm `empty_rate` và `doubleton_rate` vào `evaluate_prediction_sets()`.
     - Thêm hàm `cross_check_with_mapie(...)` dùng `mapie` (`SplitConformalClassifier` hoặc API tương ứng của `mapie==1.6.0` — cần kiểm tra API thực tế của `mapie==1.6.0` trong `.venv` trước khi code) để đối chiếu `q_hat`, `coverage`, `mean_set_size`.
   - Trong `mondrian.py`:
     - Sửa chữ ký nhận rõ `y_cal` và `y_test` tách biệt:
       ```python
       def mondrian_conformal(
           *,
           y_cal: NDArray[np.int64],
           y_prob_cal: NDArray[np.float64],
           groups_cal: NDArray[np.int64],
           y_test: NDArray[np.int64],
           y_prob_test: NDArray[np.float64],
           groups_test: NDArray[np.int64],
           method: ConformalMethod,
           alpha: float,
       ) -> dict[str, Any]:
       ```
     - Bỏ vòng lặp gọi `conformal_predict_sets` từng dòng; hỗ trợ vector hóa ngưỡng `q_hat_per_row`.
4. **Thêm `src/uncertainty/selective.py` (C2-c Selective Prediction):**
   - Triển khai score độ tin cậy (`max_prob` hoặc `1 - margin` / conformal p-value), hàm `compute_risk_coverage_curve(y_true, y_prob, coverages=...)`, tính **AURC** (Area Under Risk-Coverage Curve) và coverage đạt được tại các mức rủi ro mục tiêu `risk_targets: [0.05, 0.10, 0.15]` từ `configs/conformal.yaml`.
5. **Sửa `src/noise/confident_learning.py`:**
   - Sửa `confident_learning_mask()`: tính ngưỡng tự tin $t_c$ theo `labels == c` (Northcutt et al., 2021) thay vì `predicted == c`, kèm fallback nếu lớp nào đó rỗng.
   - Cho phép cấu hình `downweight: float = 0.1` trong `noise_robust_weights()`.
   - Thêm `compute_oof_probabilities_grouped(estimator_factory, df_train, n_folds=5, seed=42)` chạy strictly bên trong training fold theo feature-hash group.
6. **Sửa `tests/test_metrics.py` & bổ sung `src/evaluation/subgroups.py`:**
   - Sửa `test_ece_detects_miscalibration` (`y_prob = np.where(y_true == 1, 0.01, 0.99)`).
   - Tạo `src/evaluation/subgroups.py`: chuyển `assign_subgroup_labels()` vào đây (đọc `age_bins`, `age_labels` từ config) và thêm `compute_subgroup_metrics()` (TPR, FPR, equalized-odds gap, subgroup Brier/ECE).

**Checklist nghiệm thu Wave 3:**
- `make test` pass 100% (bao gồm test mới cho `mondrian_conformal`, `APS`, `MAPIE` cross-check, `BetaCalibrator`, `monotonic_lightgbm` constraints, `tune_model` determinism).

---

### Wave 4: Tách Tầng `src/pipelines/` (P0–P8), `src/explainability/`, `src/reporting/` & `src/cli.py`

**Mục tiêu:** Hoàn thiện cấu trúc chạy độc lập từng Phase theo đúng các Gate trong `AGENTS.md`.

1. **Tạo tầng `src/pipelines/` (mỗi file <= ~200 dòng, chịu trách nhiệm đọc config, chạy thử nghiệm, lưu `results/pX_*/` kèm provenance và gọi `reporting/`):**
   - `p0_audit.py`: Chuyển từ `src/data/audit.py`.
   - `p1_baselines.py`: Chạy 7 baseline models trên `RAW` vs `CLEAN` $\times$ `raw_only` vs `engineered`, lặp `5 folds x 5 seeds`, lưu per-fold scores + mean ± std + 95% CI + `train_time_s` / `infer_time_s`.
   - `p2_pitfalls.py`: Tái lập 5 leaky pipelines (`split_after_scaling`, `smote_before_split`, `no_dedup_leakage`, `tune_on_test`, `naive_impossible_values`) và xuất bảng `pitfall_inflation.csv` so sánh với clean protocol.
   - `p3_calibration.py`: Chia group-safe `fit`/`cal` trong dev fold, huấn luyện Platt/Isotonic/Temperature/Beta, xuất ECE (adaptive), Brier, log-loss, reliability curve data theo toàn cục và subgroup.
   - `p4_conformal.py`: Chạy LAC/APS + Mondrian theo `sex`, `age_band`, `bp_group` ở coverage `0.90`, `0.95`; đối chiếu `MAPIE`; xuất risk-coverage selective prediction.
   - `p5_c3_ablations.py`: Chạy ablation cho C3-A (Monotonic GBDT) & C3-B (Confident Learning reweight/prune), chạy `nadeau_bengio_corrected_ttest` và `wilcoxon_signed_rank_test`, báo cáo trung thực cả negative results nếu không có cải thiện có ý nghĩa thống kê.
   - `p6_subgroups.py`: Tổng hợp equalized-odds gap, calibration gap theo nhóm, đánh đổi coverage-fairness vs set-size.
   - `p7_explainability.py`: Dùng `src/explainability/shap_analysis.py` tính SHAP global importance, độ ổn định thứ hạng (Spearman rank correlation) qua 5 seeds, và kiểm tra chiều tác động lâm sàng (ví dụ `ap_hi`, `age_years`, `cholesterol` tăng $\rightarrow$ SHAP dương).
   - `p8_paper_assets.py`: Đánh giá duy nhất 1 lần trên tập holdout 15% bị khóa (`apply_holdout_split`), sinh các bảng LaTeX (`src/reporting/tables.py`), sinh `docs/MODEL_CARD.md` (`src/reporting/model_card.py`), và kiểm tra các giả thuyết Stretch (`AUC gap`, `ECE < 0.02`, `group coverage gap < 2pp`).
2. **Cập nhật `src/reporting/plots.py`:**
   - Sửa `plot_p0_eda_figures`: bỏ hardcode `n=1,234` và `age_labels`.
   - Bổ sung các hàm vẽ 300 dpi cho P1–P7 (ROC/calibration reliability diagrams, pitfall inflation barplot, risk-coverage curve, Mondrian coverage vs set-size trade-off, SHAP summary/stability).
3. **Mở rộng `src/cli.py` và `Makefile`:**
   - Hỗ trợ `python -m src.cli p0|p1|p2|p3|p4|p5|p6|p7|p8|all`.
   - Cập nhật `Makefile` có các target `p0`..`p8` và `make all` tái lập toàn bộ pipeline + sinh bảng/hình + chạy `lint`, `typecheck`, `test`.
4. **Cập nhật `docs/ARCHITECTURE.md` & `notebooks/run_benchmark_kaggle.ipynb`:**
   - Viết `docs/ARCHITECTURE.md` mô tả kiến trúc phân tầng, hợp đồng chống rò rỉ dữ liệu, và luồng phụ thuộc P0–P8.
   - Thêm 1 thin notebook wrapper mẫu trong `notebooks/` chỉ gọi `!python -m src.cli ...` để chạy trên Kaggle/Colab free tier.

---

### Wave 5: Hoàn thiện Bộ Test & Kiểm soát Chất lượng

**Mục tiêu:** Đảm bảo mọi module và quy tắc bất biến đều có kiểm thử tự động.

1. Mở rộng `tests/test_no_leakage.py`:
   - Kiểm tra `split_train_calibration_grouped` không trùng feature hash giữa `train_fit` và `cal`.
   - Kiểm tra inner CV trong `tune_model` không rò rỉ feature hash.
2. Thêm `tests/test_models_and_tuning.py`:
   - Kiểm tra `build_monotonic_gbdt` thực sự gán `+1` cho `ap_hi`, `ap_lo`, `age_years`, `cholesterol`, `gluc`, `bmi`, `map_bp`, `pulse_pressure` và `-1` cho `active`.
   - Kiểm tra `tune_model` cho kết quả giống hệt nhau khi chạy lại cùng `inner_seed`, và `best_params` áp được vào estimator.
3. Thêm `tests/test_calibration.py`:
   - Kiểm tra 4 calibrators giữ xác suất trong `[0, 1]`, raise `RuntimeError` trước khi `fit()`, và `BetaCalibrator` giữ tham số $a \ge 0, b \ge 0$.
4. Mở rộng `tests/test_conformal.py`:
   - Kiểm tra `mondrian_conformal` với kích thước `n_cal != n_test` (ngăn bug cũ tái diễn).
   - Kiểm tra `APS` không tạo tập rỗng vô lý ở điểm tự tin cao và đối chiếu chênh lệch lượng tử `q_hat` với `MAPIE`.
   - Kiểm tra `selective.py` risk-coverage monotonicity (giảm coverage trên mô hình có thứ hạng tốt làm giảm/không tăng risk ở vùng tự tin cao).
5. Thêm `tests/test_cli_smoke.py`:
   - Chạy `src.cli.main(["p0", ...])` trên thư mục tạm `tmp_path` (hoặc subset nhỏ).

---

## 5. Checklist Nghiệm thu Sau Refactor (Definition of Done)

Sau khi hoàn thành toàn bộ refactor, dự án đạt chuẩn khi thỏa mãn đầy đủ các điều kiện sau:

- [ ] **Git & Data hygiene:** `git ls-files` không chứa `*.csv` dữ liệu thô hay `*.pdf`; chỉ còn `data/download.sh`.
- [ ] **Cấu hình thống nhất:** Không có tham số trùng lặp giữa các file trong `configs/`; mọi pipeline đọc cấu hình qua `src/core/config.py`.
- [ ] **Zero-leakage invariant:** Đã kiểm thử tự động cho 3 ranh giới: (1) `dev` vs locked `final_test`, (2) CV `train` vs `val`, (3) `train_fit` vs `cal` và inner Optuna CV.
- [ ] **Không còn bug logic đã phát hiện:** `mondrian_conformal`, `APS`, `monotonic_gbdt`, `BetaCalibrator`, `TemperatureCalibrator`, `confident_learning_mask`, và `test_ece_detects_miscalibration` đều đã được sửa và có unit test bảo vệ.
- [ ] **Tái lập toàn phần (`make all`):**
  ```bash
  make lint       # ruff check + format check pass 0 lỗi
  make typecheck  # mypy src pass 0 lỗi
  make test       # pytest pass 100%, không skip/nới lỏng assertion
  make all        # chạy tuần tự và sinh đầy đủ results/, figures/, docs/
  ```
- [ ] **Chốt 15% Holdout Test:** Tập `final_test` trong `split_manifest.json` chỉ được đụng đến **duy nhất 1 lần** tại Phase P8.
