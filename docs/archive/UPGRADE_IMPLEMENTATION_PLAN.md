> **SUPERSEDED — ARCHIVED PLANNING DOCUMENT (2026-11-29).**
> The work items in this plan were implemented or explicitly deferred in the
> refactor branch. This file is retained for audit trail only. It is **not** a
> results report and **must not be cited**. Current protocol: see
> [`../PROTOCOL_CHANGELOG.md`](../PROTOCOL_CHANGELOG.md). Current status: see
> [`../HANDOVER.md`](../HANDOVER.md).

# Kế hoạch triển khai nâng cấp — `cvd-risk-prediction-benchmark`

> Tài liệu này là **hướng dẫn sửa code chi tiết**, không phải báo cáo kết quả.
> Mọi con số trong tài liệu là số **đã kiểm chứng từ code/dữ liệu hiện có** hoặc là
> **ngưỡng thiết kế** (design target), không phải kết quả thực nghiệm mới.
> Không được trích dẫn bất kỳ con số nào ở đây vào paper khi chưa chạy lại code.

- **Trạng thái repo khi viết tài liệu:** HEAD `5dfc6a8`, P0 đã có artifact, P1–P8 chưa chạy.
- **Nguyên tắc:** sửa tính hợp lệ (validity) trước, mở rộng (coverage) sau.
  Một kết quả sai protocol nhanh hơn không có giá trị; một kết quả đúng protocol
  nhưng thiếu nhánh phân tích vẫn có thể cứu được.
- **Đơn vị công việc:** mỗi mục dưới đây là một PR nhỏ, tự chứa, có test và
  acceptance criteria. Không gộp nhiều mục vào một commit.
- **Code trong tài liệu là skeleton**, không phải bản dán nguyên văn. Trước khi
  dán, đối chiếu signature thật trong file đích; tài liệu cố ý không ghi số dòng
  vì chúng sẽ lệch sau mỗi commit.

### TL;DR — 5 việc phải làm trước khi chạy lại P1–P8

1. **Tách `conf_df` khỏi `cal_df`** trong P4/P6/P8 (conformal coverage hiện không
   còn đúng finite-sample).
2. **Tách `tune_df` khỏi `eval_df`** trong P1 (tuning hiện nhìn thấy 80% validation
   rows).
3. **Chạy P3/P4/P6 với ≥5 seed** và báo CI, không chỉ 1 fold.
4. **Thêm MCE, calibration slope/intercept, DeLong, McNemar** trước khi viết bảng.
5. **P8 phải yêu cầu `--confirm-holdout`** và verify manifest hash trước khi chạm
   test set.

Nếu chỉ có thời gian cho một đợt: làm **Đợt 0**. Mọi thứ khác đều vô nghĩa nếu
coverage và tuning còn leakage.

### Mục lục

| Mục | Nội dung |
|---|---|
| 0 | Cách dùng, quy ước, definition of done |
| 1 | Hiện trạng, lỗi phải sửa, số P0 |
| 2 | **Đợt 0** — validity fixes (V1–V4) |
| 3 | **Đợt 1** — data & features |
| 4 | **Đợt 2** — metrics & significance |
| 5 | **Đợt 3** — models & tuning |
| 6 | **Đợt 4** — conformal & selective |
| 7 | **Đợt 5** — P2 pitfalls |
| 8 | **Đợt 6** — C3 ablations |
| 9 | **Đợt 7** — explainability |
| 10 | **Đợt 8** — paper assets |
| 11 | Config, CLI, test, CI |
| 12 | Thứ tự PR, compute budget |
| 13 | Risk register |
| 14 | Gate report template |
| 15 | Checklist tổng |
| 16 | Điều không được làm |
| 17 | Liên hệ tài liệu khác |

---

## 0. Cách dùng tài liệu

### 0.1 Quy ước

| Ký hiệu | Ý nghĩa |
|---|---|
| `[BLOCKER]` | Phải xong trước khi chạy P1–P8, nếu không kết quả không dùng được |
| `[HIGH]` | Cần cho paper Q3/Q4, có thể chạy song song sau blocker |
| `[MEDIUM]` | Tăng chất lượng/độ phủ, không chặn submission |
| `[OPTIONAL]` | Chỉ làm nếu còn budget, phải báo cáo là optional |
| `AC:` | Acceptance criteria — điều kiện nghiệm thu, kiểm tra được bằng máy |

### 0.2 Nhánh và commit

```bash
git switch -c upgrade/validity-fixes
# mỗi mục: 1 commit, message dạng:
# fix(conformal): separate calibration and conformal-quantile data
# feat(features): add is_hypotensive flag and engineered_extended set
# test(conformal): assert finite-sample coverage on synthetic exchangeable data
```

### 0.3 Definition of Done cho mọi mục

1. `make lint` pass.
2. `make typecheck` pass.
3. `make test` pass, có test mới cho hành vi mới.
4. Không thay đổi ngầm kết quả P0 đã công bố (trừ khi có mục "re-run P0").
5. Nếu thay đổi protocol: ghi vào `docs/PROTOCOL_CHANGELOG.md` (tạo mới) với
   ngày, lý do, phạm vi ảnh hưởng, commit hash.
6. Nếu thay đổi output schema: cập nhật `src/reporting/tables.py` và test tương ứng.

### 0.4 Thứ tự thực thi bắt buộc

```
Đợt 0 (validity)  ->  Đợt 1 (data/features)  ->  Đợt 2 (metrics)
      ->  Đợt 3 (models/tuning)  ->  Đợt 4 (conformal/selective)
      ->  Đợt 5 (P2 pitfalls)  ->  Đợt 6 (C3)  ->  Đợt 7 (SHAP)
      ->  Đợt 8 (paper assets)
```

Lý do: Đợt 1 đổi schema feature; Đợt 2 đổi cột metric; Đợt 3–4 tiêu thụ cả hai.
Làm ngược thứ tự sẽ phải sửa lại pipeline hai lần.

---

## 1. Hiện trạng và phạm vi sửa

### 1.1 Những gì đã đúng (không được phá)

- Locked holdout 85/15 theo **feature-hash group**, có manifest SHA-256
  (`src/data/splitter.py`). Đây là điểm mạnh nhất của repo, giữ nguyên.
- Dedup trước khi split; `tests/test_no_leakage.py` đã assert zero overlap.
- Preprocessing nằm trong `sklearn.Pipeline`, fit trong từng fold.
- P0 audit có provenance (seed, config hash, git hash).
- 33 test pass; lint/typecheck sạch.

### 1.2 Những lỗi phải sửa trước khi tin bất kỳ số nào

| ID | Mức | File | Lỗi |
|---|---|---|---|
| V1 | `[BLOCKER]` | `src/pipelines/p4_conformal.py`, `p6_subgroups.py` | Fit Platt trên `cal_df`, rồi tính conformal quantile **cũng trên `cal_df`** → mất tính exchangeability, coverage hữu hạn không còn đúng |
| V2 | `[BLOCKER]` | `src/pipelines/p1_baselines.py` | Tune một lần trên training set của fold 0, dùng lại cho cả 25 outer folds → optimistic bias nhẹ, không nhất quán |
| V3 | `[BLOCKER]` | `p3_calibration.py`, `p4_conformal.py`, `p6_subgroups.py` | P3 chạy 5 fold nhưng chỉ 1 seed; P4/P6 chỉ 1 fold, 1 seed → không có CI, không đạt yêu cầu repeated 5-fold × ≥5 seeds trong `AGENTS.md` |
| V4 | `[HIGH]` | `p8_paper_assets.py` | Holdout cuối chỉ đánh giá 3 biến thể LightGBM, chỉ CLEAN, chỉ `age_band`; không CI, không DeLong/McNemar |
| V5 | `[HIGH]` | `src/features/engineering.py` | Thiếu cờ huyết áp thấp; `bp_stage` gộp hypotension vào stage 0; không có feature set mở rộng |
| V6 | `[HIGH]` | `src/evaluation/metrics.py` | Thiếu MCE, calibration slope/intercept, DCA; significance thiếu DeLong, McNemar |
| V7 | `[MEDIUM]` | `src/data/variants.py` | Chỉ có ngưỡng cố định; chưa có mode quantile, chưa có `target_balance_delta` |
| V8 | `[MEDIUM]` | `src/models/registry.py` | Không có ensemble (soft-voting/stacking); monotonic GBDT chưa được kiểm tra nhất quán giữa các backend |
| V9 | `[MEDIUM]` | `src/uncertainty/selective.py` | Chỉ có "coverage tại risk target"; chưa có bảng "risk tại coverage cố định" và chưa so sánh uncertainty ranking |
| V10 | `[MEDIUM]` | `src/reporting/plots.py` | Thiếu reliability diagram theo nhóm, DCA plot, P0 heatmap, SHAP beeswarm/dependence |

### 1.3 Các con số P0 đã kiểm chứng (dùng làm regression baseline)

Chỉ dùng để test hồi quy, **không** trích vào paper nếu chưa chạy lại trên commit mới.

| Chỉ số | Giá trị |
|---|---|
| Tổng rows | 70,000 |
| Duplicates bỏ `id` | 24 |
| Nhóm feature trùng nhưng label xung đột | 17 nhóm / 34 rows |
| `ap_hi < ap_lo` | 1,234 rows |
| CLEAN giữ lại | 68,584 rows (1.99% removed so với RAW đã dedup 69,976 rows) |
| CVD rate removed vs retained | 74.57% vs 49.48% |
| Dev/test RAW | 59,478 / 10,498 |
| Dev/test CLEAN | 58,302 / 10,282 |
| `CLEAN_QUANTILE_P4` loại | 12.7% RAW (không phải 18.4%) |

> **Cảnh báo provenance:** `results/p0_audit/audit_summary.json` hiện được tạo từ
> commit `878df7f` ở trạng thái dirty, không khớp HEAD `5dfc6a8`. Phải re-run P0
> trên commit sạch trước khi dùng làm baseline trong paper.

> **Cảnh báo viết paper:** các tỉ lệ hypotension/stage trong `RESEARCH_UPGRADE_GUIDE.md`
> phần lớn tính trên RAW (có outlier), không phải CLEAN. Phải tính lại trên variant
> được dùng và ghi rõ variant trong caption.

---

## 2. Đợt 0 — Validity fixes `[BLOCKER]`

Mục tiêu: làm cho P3/P4/P6/P8 có thể bảo vệ trước reviewer. **Không thêm feature,
không đổi model** trong đợt này.

### 2.1 V1 — Tách dữ liệu calibration và dữ liệu tính conformal quantile

#### 2.1.1 Vấn đề

Luồng hiện tại trong `p4_conformal.py`:

```python
fit_df, cal_df = split_train_calibration_grouped(tr_df, cal_fraction=..., seed=seed)
pipe.fit(fit_df, ...)                      # fit model trên fit_df
prob_cal_raw = pipe.predict_proba(cal_df)  # cal_df dùng để fit calibrator
calibrator = build_calibrator("platt").fit(y_cal, prob_cal_raw)
prob_cal_mat = calibrator.predict_proba(prob_cal_raw)
q_hat = calibrate_quantile(y_cal, prob_cal_mat, ...)   # LẠI dùng cal_df
```

`cal_df` vừa được dùng để **fit calibrator**, vừa được dùng để **ước lượng phân vị
conformal**. Với split conformal, điểm calibration phải độc lập với mọi thứ đã
dùng để xây dựng score function. Ở đây score function (calibrator) đã "nhìn thấy"
`cal_df`, nên `q_hat` bị lệch xuống và coverage thực tế thường **thấp hơn** mức
danh nghĩa, đặc biệt ở các nhóm nhỏ.

#### 2.1.2 Thiết kế sửa

Chia `tr_df` thành **ba** phần theo group-hash (không phải row-level):

```
tr_df (85% dev, trong đó phần train của fold)
├── fit_df      55%  -> fit model
├── cal_df      20%  -> fit calibrator (Platt/isotonic/beta/temperature)
└── conf_df     25%  -> tính conformal quantile q_hat
```

Tỉ lệ là design choice, ghi vào config. Với 59,478 dev rows và 5-fold,
mỗi fold train ≈ 47,582 rows → fit ≈ 26,170, cal ≈ 9,516, conf ≈ 11,895.
Đủ lớn cho cả Mondrian theo `bp_group` (nhóm nhỏ nhất ~vài trăm).

Nếu muốn giữ nguyên lượng dữ liệu fit model, có thể dùng
`fit_df 70% / cal_df 15% / conf_df 15%`; nhưng khi đó nhóm Mondrian nhỏ
có thể < 200 điểm và coverage nhóm sẽ dao động mạnh. **Khuyến nghị 55/20/25.**

#### 2.1.3 Hàm mới trong `src/data/splitter.py`

```python
@dataclass(frozen=True)
class TripleSplit:
    """Group-hash-safe fit/calibration/conformal partition."""

    fit_idx: np.ndarray
    cal_idx: np.ndarray
    conf_idx: np.ndarray


def split_fit_cal_conf_grouped(
    df: pd.DataFrame,
    *,
    cal_fraction: float = 0.20,
    conf_fraction: float = 0.25,
    seed: int = 42,
) -> TripleSplit:
    """Split rows into fit/cal/conf by exact feature hash, stratifying on target.

    All rows sharing a feature hash land in the same partition, so conflicting-label
    duplicates can never leak across fit/cal/conf.
    """
    if not 0.0 < cal_fraction < 1.0:
        raise ValueError("cal_fraction must be in (0, 1)")
    if not 0.0 < conf_fraction < 1.0:
        raise ValueError("conf_fraction must be in (0, 1)")
    if cal_fraction + conf_fraction >= 1.0:
        raise ValueError("cal_fraction + conf_fraction must be < 1")

    groups = compute_feature_hashes(df)
    agg, strata = _build_group_strata(df, groups)

    # First cut: fit vs (cal + conf)
    holdout_fraction = cal_fraction + conf_fraction
    sss_outer = StratifiedShuffleSplit(
        n_splits=1, test_size=holdout_fraction, random_state=seed
    )
    fit_grp_pos, hold_grp_pos = next(sss_outer.split(agg, strata))

    # Second cut: cal vs conf, stratified within holdout
    hold_agg = agg.iloc[hold_grp_pos].reset_index(drop=True)
    hold_strata = strata[hold_grp_pos]
    relative_conf = conf_fraction / holdout_fraction
    sss_inner = StratifiedShuffleSplit(
        n_splits=1, test_size=relative_conf, random_state=seed + 1
    )
    cal_pos, conf_pos = next(sss_inner.split(hold_agg, hold_strata))

    fit_hashes = set(agg["group_hash"].iloc[fit_grp_pos].tolist())
    cal_hashes = set(hold_agg["group_hash"].iloc[cal_pos].tolist())
    conf_hashes = set(hold_agg["group_hash"].iloc[conf_pos].tolist())

    if fit_hashes & cal_hashes or fit_hashes & conf_hashes or cal_hashes & conf_hashes:
        raise AssertionError("Leakage detected across fit/cal/conf partitions")

    hash_series = pd.Series(groups.to_numpy(), index=df.index)
    return TripleSplit(
        fit_idx=np.flatnonzero(hash_series.isin(fit_hashes).to_numpy()),
        cal_idx=np.flatnonzero(hash_series.isin(cal_hashes).to_numpy()),
        conf_idx=np.flatnonzero(hash_series.isin(conf_hashes).to_numpy()),
    )
```

Ghi chú triển khai:

- `_build_group_strata` đang là private; có thể tái sử dụng trong cùng module.
- Dùng `pd.Series(...).isin(...)` một lần cho mỗi partition, không lặp theo từng
  hash (tránh O(n_groups × n)).
- Trả về index **theo vị trí hàng** (0..n-1), khớp với cách
  `generate_grouped_cv_folds` đang trả về.

#### 2.1.4 Sửa `src/pipelines/p4_conformal.py`

Thay block split + calibrate:

```python
from src.data.splitter import split_fit_cal_conf_grouped

triple = split_fit_cal_conf_grouped(
    tr_df,
    cal_fraction=cfg.base.splits.cal_fraction_within_train,
    conf_fraction=cfg.base.splits.conf_fraction_within_train,
    seed=seed,
)
fit_df = tr_df.iloc[triple.fit_idx].reset_index(drop=True)
cal_df = tr_df.iloc[triple.cal_idx].reset_index(drop=True)
conf_df = tr_df.iloc[triple.conf_idx].reset_index(drop=True)

pipe.fit(fit_df, fit_df[TARGET_COL].to_numpy(dtype=np.int64))

# Calibrator chỉ fit trên cal_df
calibrator = build_calibrator(cfg.calibration.primary_method).fit(
    cal_df[TARGET_COL].to_numpy(dtype=np.int64),
    pipe.predict_proba(cal_df)[:, 1],
)

# Conformal quantile chỉ dùng conf_df
y_conf = conf_df[TARGET_COL].to_numpy(dtype=np.int64)
prob_conf = to_binary_prob_matrix(
    calibrator.predict_proba(pipe.predict_proba(conf_df)[:, 1])
)
y_val = va_df[TARGET_COL].to_numpy(dtype=np.int64)
prob_val = to_binary_prob_matrix(
    calibrator.predict_proba(pipe.predict_proba(va_df)[:, 1])
)
```

Sau đó thay mọi `y_cal`/`prob_cal_mat` trong vòng lặp coverage bằng
`y_conf`/`prob_conf`. **Không** đổi tên biến lung tung; giữ tên `y_cal` sẽ khiến
reviewer tưởng vẫn còn bug.

#### 2.1.5 Sửa `src/pipelines/p6_subgroups.py`

Cùng thay đổi. Ngoài ra P6 phải dùng **cùng** `conf_df` cho mọi nhóm
(Mondrian chỉ chia quantile theo nhóm, không chia thêm dữ liệu).

#### 2.1.6 Sửa `p8_paper_assets.py`

Nếu P8 refit mô hình cuối trên dev, phải tách tương tự:

```
dev_df -> fit (70%) / cal (15%) / conf (15%)
```

rồi báo cáo coverage trên **test set đã khóa**. Tuyệt đối không dùng test để chọn
`q_hat` hay calibrator.

#### 2.1.7 Config

`configs/base.yaml`, mục `splits`:

```yaml
splits:
  n_folds: 5
  seeds: [42, 101, 202, 303, 404]   # giữ nguyên giá trị đang có trong configs/base.yaml
  test_size: 0.15
  cal_fraction_within_train: 0.20   # dùng cho fit calibrator
  conf_fraction_within_train: 0.25  # dùng cho conformal quantile
```

`src/core/config_schema.py`: thêm field `conf_fraction_within_train: float` với
validator `0 < x < 1` và `cal + conf < 1`. Cập nhật `to_hashable_dict()` để
config hash thay đổi (đây là hành vi mong muốn: protocol mới = hash mới).

#### 2.1.8 Test

`tests/test_conformal.py` thêm:

```python
def test_split_fit_cal_conf_has_no_hash_overlap() -> None:
    df = make_synthetic_grouped_frame(n=5000, seed=0)
    triple = split_fit_cal_conf_grouped(df, cal_fraction=0.2, conf_fraction=0.25, seed=42)
    hashes = compute_feature_hashes(df).to_numpy()
    fit_h, cal_h, conf_h = hashes[triple.fit_idx], hashes[triple.cal_idx], hashes[triple.conf_idx]
    assert not (set(fit_h) & set(cal_h))
    assert not (set(fit_h) & set(conf_h))
    assert not (set(cal_h) & set(conf_h))
    assert len(fit_h) + len(cal_h) + len(conf_h) == len(df)


def test_split_conformal_coverage_on_exchangeable_data() -> None:
    """Coverage phải xấp xỉ 1 - alpha trên dữ liệu exchangeable, sai số 2pp."""
    rng = np.random.default_rng(0)
    n = 20_000
    y = rng.integers(0, 2, size=n)
    p = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.1, size=n), 1e-6, 1 - 1e-6)
    triple = split_fit_cal_conf_grouped(pd.DataFrame({"y": y}), ...)  # cần feature hash
    ...
```

Lưu ý: test coverage cần dữ liệu có cột feature hợp lệ để `compute_feature_hashes`
chạy. Cách gọn hơn: test trực tiếp `calibrate_quantile` + `conformal_predict_sets`
trên mảng synthetic, và test riêng phần split ở trên. Không cần ép hai thứ vào
một test.

Test hồi quy quan trọng nhất:

```python
def test_conformal_quantile_uses_disjoint_data() -> None:
    """Nếu ai đó vô tình dùng lại cal_df, test này phải fail."""
    # monkeypatch calibrate_quantile để ghi lại id() của mảng đầu vào
    # assert mảng dùng cho quantile không phải mảng đã dùng fit calibrator
```

Cách thực dụng hơn: thêm `assert` trong pipeline (chế độ `strict`):

```python
if cfg.base.project.strict_validity_checks:
    assert not np.shares_memory(prob_cal_raw, prob_conf), "cal/conf arrays must be disjoint"
```

#### 2.1.9 AC

- [ ] `split_fit_cal_conf_grouped` tồn tại, có type hints, có docstring.
- [ ] Không còn `calibrate_quantile(y_cal, prob_cal_mat, ...)` trong P4/P6/P8.
- [ ] Coverage thực nghiệm trên synthetic exchangeable data nằm trong
      `[target - 0.02, target + 0.02]` cho 90% và 95%.
- [ ] Mondrian coverage theo nhóm nhỏ nhất vẫn có ≥ 200 điểm conf.
- [ ] Config hash thay đổi; P0 artifact cũ vẫn đọc được (không phá schema cũ).
- [ ] `docs/PROTOCOL_CHANGELOG.md` ghi rõ V1.

### 2.2 V2 — Tuning không được nhìn thấy dữ liệu đánh giá

#### 2.2.1 Vấn đề

`p1_baselines.py` hiện tại:

```python
if tune:
    first_train_idx = folds[0][2]          # training set của fold 0
    tune_res = tune_model(model_name, dev_df.iloc[first_train_idx], ...)
    clf_params = dict(tune_res["best_params"])

for seed, fold_idx, tr_idx, va_idx in folds:
    pipe = build_model_pipeline(..., clf_params=clf_params)
    ...  # đánh giá trên va_idx
```

Với seed đầu tiên, `va_idx` của fold 0 **nằm trong** `first_train_idx` của các
fold khác? Không — nhưng `first_train_idx` chứa 4/5 dev, tức là **chứa toàn bộ
validation rows của 4 fold còn lại**. Vì vậy hyperparameter đã "thấy" nhãn của
80% các điểm mà ta gọi là validation. Đây là leakage mức nhẹ nhưng có thật, và
nó không biến mất khi tăng số seed.

#### 2.2.2 Thiết kế sửa: dedicated tuning split (khuyến nghị)

Carve một phần dev làm **tuning set**, loại hẳn khỏi outer CV:

```
dev_df (85%)
├── tune_df   20%  -> chỉ dùng cho Optuna (inner CV)
└── eval_df   80%  -> outer repeated CV, không dính dáng tới tuning
```

- Tuning set và eval set **không overlap theo feature hash**.
- Outer CV chạy trên `eval_df` với `n_folds=5`, `seeds=5` → 25 fold.
- Kết quả P1 báo cáo trên `eval_df`; ghi rõ trong caption: "evaluated on 80% of
  the development cohort; 20% reserved for hyperparameter search".
- Final holdout 15% vẫn không bị chạm.

Hệ quả cần ghi trong paper: P1 đo trên 80% dev, còn P8 refit trên 100% dev rồi
đánh giá test. Hai con số **không** so sánh trực tiếp được; chênh lệch nhỏ giữa
P1 và P8 là kỳ vọng, không phải bug.

Hàm mới trong `src/data/splitter.py`:

```python
@dataclass(frozen=True)
class TuningSplit:
    tune_idx: np.ndarray
    eval_idx: np.ndarray


def split_tuning_eval_grouped(
    df: pd.DataFrame,
    *,
    tune_fraction: float = 0.20,
    seed: int = 42,
) -> TuningSplit:
    """Carve a group-hash-disjoint tuning set that never enters outer CV."""
    if not 0.05 <= tune_fraction <= 0.40:
        raise ValueError("tune_fraction must be in [0.05, 0.40]")
    groups = compute_feature_hashes(df)
    agg, strata = _build_group_strata(df, groups)
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=tune_fraction, random_state=seed
    )
    eval_pos, tune_pos = next(sss.split(agg, strata))
    tune_hashes = set(agg["group_hash"].iloc[tune_pos].tolist())
    is_tune = pd.Series(groups.to_numpy()).isin(tune_hashes).to_numpy()
    return TuningSplit(
        tune_idx=np.flatnonzero(is_tune),
        eval_idx=np.flatnonzero(~is_tune),
    )
```

Sửa `run_p1_baselines`:

```python
for variant in active_variants:
    dev_df = load_dev_cohort(cfg, variant, data_path=data_path)
    tuning_split = split_tuning_eval_grouped(
        dev_df, tune_fraction=cfg.models.tuning.tune_fraction, seed=cfg.base.project.random_seed
    )
    eval_df = dev_df.iloc[tuning_split.eval_idx].reset_index(drop=True)
    tune_df = dev_df.iloc[tuning_split.tune_idx].reset_index(drop=True)
    y_eval = eval_df[TARGET_COL].to_numpy(dtype=np.int64)
    folds = generate_repeated_cv_splits(
        eval_df, n_folds=cfg.base.splits.n_folds, seeds=active_seeds
    )

    for feature_set in active_features:
        for model_name in active_models:
            clf_params = None
            if tune:
                tune_res = tune_model(
                    model_name, tune_df, feature_set=feature_set,
                    tuning_config=cfg.models.tuning,
                )
                clf_params = dict(tune_res["best_params"])
                tuned_params_log[f"{variant}__{feature_set}__{model_name}"] = tune_res
            for seed, fold_idx, tr_idx, va_idx in folds:
                pipe = build_model_pipeline(
                    model_name, feature_set, seed=seed,
                    model_family=spec.family, clf_params=clf_params,
                )
                y_prob, train_t, infer_t = fit_and_predict_timed(
                    pipe,
                    eval_df.iloc[tr_idx],      # PHẢI là eval_df, không phải dev_df
                    y_eval[tr_idx],
                    eval_df.iloc[va_idx],
                )
                metrics = compute_classification_metrics(y_eval[va_idx], y_prob, ...)
```

Lưu ý: `tune_df` dùng chung cho mọi feature_set trong cùng variant — chấp nhận
được vì tuning set không tham gia đánh giá. Nếu muốn chặt hơn, dùng cùng
`tune_fraction` nhưng seed khác nhau cho từng feature_set; **không cần thiết** và
làm phức tạp báo cáo.

#### 2.2.3 Phương án B — nested tuning (chỉ cho sensitivity)

Với 2 model mạnh nhất (LightGBM, CatBoost), chạy nested:

```python
for seed, fold_idx, tr_idx, va_idx in folds[:5]:          # 1 seed × 5 fold
    tune_res = tune_model(model_name, dev_df.iloc[tr_idx], ...)   # tune trên outer-train
    pipe = build_model_pipeline(model_name, ..., clf_params=tune_res["best_params"])
    pipe.fit(...); predict(va_idx)
```

Chi phí: 2 model × 5 fold × 20 trials × 5 inner folds = 1,000 fits. Chấp nhận
được trên CPU. Mục đích: chứng minh ranking của Option A không đổi. Ghi vào
`results/p1_baselines/p1_nested_sensitivity.csv`.

#### 2.2.4 Config

`configs/models.yaml`, mục `tuning`:

Giữ đúng cấu trúc hiện có (`tuning.optuna`), chỉ thêm 2 key ở cấp `tuning`:

```yaml
tuning:
  optuna:
    n_trials: 20
    inner_folds: 5
    inner_seeds: [42]
    metric: roc_auc
    direction: maximize
  tune_fraction: 0.20
  nested_sensitivity_models: [lightgbm, catboost]
```

`src/core/config.py` (`_load_models_config`) đọc thêm:

```python
tuning=TuningConfig(
    ...,
    tune_fraction=float(raw["tuning"].get("tune_fraction", 0.20)),
    nested_sensitivity_models=tuple(raw["tuning"].get("nested_sensitivity_models", ())),
)
```

`src/core/config_schema.py`: thêm `tune_fraction` và `nested_sensitivity_models`
vào `TuningConfig`.

#### 2.2.5 Test

```python
def test_tuning_eval_split_is_hash_disjoint() -> None:
    df = make_synthetic_grouped_frame(n=10_000, seed=1)
    split = split_tuning_eval_grouped(df, tune_fraction=0.2, seed=42)
    hashes = compute_feature_hashes(df).to_numpy()
    assert not (set(hashes[split.tune_idx]) & set(hashes[split.eval_idx]))
    assert len(split.tune_idx) + len(split.eval_idx) == len(df)


def test_p1_never_tunes_on_eval_rows(monkeypatch) -> None:
    """tune_model phải nhận đúng tune_df, không phải eval_df."""
    captured: dict[str, int] = {}
    real_tune = src.pipelines.p1_baselines.tune_model
    def spy(model_name, df_train, **kwargs):
        captured["n_rows"] = len(df_train)
        return real_tune(model_name, df_train, **kwargs)
    monkeypatch.setattr(src.pipelines.p1_baselines, "tune_model", spy)
    run_p1_baselines(..., tune=True, models=["logistic_regression"])
    assert captured["n_rows"] < len(load_dev_cohort(...))
```

Test thứ hai hơi nặng; có thể thay bằng test đơn vị trên `split_tuning_eval_grouped`
+ review code. Ưu tiên test thứ nhất.

#### 2.2.6 AC

- [ ] Không còn `folds[0][2]` trong `p1_baselines.py`.
- [ ] `tune_df` và `eval_df` hash-disjoint, có test.
- [ ] `p1_summary.json` ghi `n_tuning_rows`, `n_eval_rows`, `tune_fraction`.
- [ ] Nested sensitivity chạy được với `--nested-sensitivity` (flag CLI mới),
      kết quả lưu riêng, không trộn vào bảng chính.

### 2.3 V3 — Repeated seeds cho P3/P4/P6

#### 2.3.1 Vấn đề

- P3: `for fold_idx, (tr_idx, va_idx) in enumerate(folds)` với `folds` sinh từ
  **một** seed. Có 5 fold nhưng 0 lần lặp seed → CI chỉ phản ánh fold variance,
  không phản ánh split variance.
- P4: `generate_grouped_cv_folds(...)[0]` → đúng 1 fold.
- P6: cùng lỗi.

`AGENTS.md` yêu cầu "mean ± std và 95% CI over repeated stratified 5-fold CV ×
≥5 seeds". P3/P4/P6 hiện không đáp ứng.

#### 2.3.2 Thiết kế

Dùng lại `generate_repeated_cv_splits(df, n_folds, seeds)` (đã có) cho cả ba phase.

P3:

```python
for variant in active_variants:
    dev_df = load_dev_cohort(cfg, variant, data_path=data_path)
    for seed in cfg.base.splits.seeds:
        folds = generate_grouped_cv_folds(dev_df, n_splits=n_folds, seed=seed)
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            ...
            fold_rows.append({..., "seed": seed, "fold": fold_idx, ...})
```

Sau đó:

```python
summary_df = summarize_repeated_cv_metrics(
    per_fold_df,
    group_cols=("variant", "model", "calibrator"),
    metric_cols=("auc", "brier", "log_loss", "ece", "mce", "calibration_slope", "calibration_intercept"),
    n_bootstrap=cfg.c3.significance.n_bootstrap,
    seed=cfg.base.project.random_seed,
)
```

`summarize_repeated_cv_metrics` đã trả `*_mean`, `*_std`, `*_ci_low`,
`*_ci_high`, nhưng CI hiện bootstrap trên **fold values** (coi như iid). Với
repeated CV, thay bằng cluster bootstrap theo `seed` (mục 4.7). Nếu chưa làm
Đợt 2, ghi rõ `ci_method="fold_bootstrap"` để không hiểu nhầm.

Reliability diagram: hiện chỉ vẽ cho `CLEAN` + `fold_idx == 0`. Với 5 seed, lưu
**per-fold** curves kèm `seed`/`fold`, rồi vẽ mean ± 95% CI trên một grid
uniform cố định (adaptive bins khác nhau giữa các fold nên không average trực
tiếp được). Nếu chỉ muốn một hình minh họa, chọn `seed=seeds[0], fold=0` và ghi
rõ trong caption — nhưng khi đó không được gọi là "average reliability".

P4/P6: lặp `for seed in seeds: for fold_idx, (tr, va) in enumerate(folds)`, mỗi
lần fit lại model + calibrator + quantile. Chi phí: 5 seed × 5 fold = 25 fits
cho mỗi (variant, model). Với LightGBM ~2–4 s/fit trên 47k rows → ~2 phút. Chấp
nhận được.

Quan trọng: **không** dùng chung `q_hat` giữa các seed. Mỗi seed có split riêng,
calibrator riêng, quantile riêng.

#### 2.3.3 Tổng hợp coverage

Với mỗi (target_coverage, method, group_axis, group_value), báo cáo:

- `coverage_mean`, `coverage_std`, `coverage_ci_low`, `coverage_ci_high`
- `coverage_gap_vs_target = coverage_mean - target_coverage`
- `n_folds`, `n_seeds`
- `worst_group_gap` (max |gap| trên các nhóm)

Thêm cột `coverage_ok` = CI chứa target. Nếu CI không chứa target → ghi rõ trong
paper là "finite-sample coverage failed for group X", không được im lặng.

#### 2.3.4 Test

```python
def test_p4_reports_multiple_seeds(tmp_path) -> None:
    payload = run_p4_conformal(..., seeds=[42, 101], max_folds=2)
    df = pd.read_csv(tmp_path / "p4_split_conformal.csv")
    assert df["seed"].nunique() == 2
    assert df["fold"].nunique() == 2
    assert {"coverage_ci_low", "coverage_ci_high"} <= set(df.columns)
```

Thêm tham số `max_folds` / `seeds` vào signature P4/P6 để test nhanh; mặc định
lấy từ config.

#### 2.3.5 AC

- [ ] P3/P4/P6 có cột `seed`, chạy đủ 5 seed mặc định.
- [ ] Mọi bảng tóm tắt có mean, std, CI 95%.
- [ ] `results/*/…summary.csv` có `n_seeds`, `n_folds`.
- [ ] Hình P4/P6 có error bar (CI) thay vì bar đơn.

### 2.4 V4 — P8 phải là "paper assets", không phải "3 biến thể LGBM"

#### 2.4.1 Vấn đề

`p8_paper_assets.py` hiện:

- Chỉ chọn `lightgbm` và một vài biến thể hardcode.
- Chỉ variant `CLEAN`.
- Chỉ nhóm `age_band`.
- Không CI, không DeLong, không McNemar.
- Refit trên dev rồi đánh giá test **một lần**, nhưng không kiểm tra manifest hash
  trước khi đánh giá → có thể vô tình đánh giá trên split khác.

#### 2.4.2 Thiết kế

P8 chia thành 3 bước rõ ràng:

**Bước 1 — Chọn ứng viên (trên dev only).** Đọc `p1_summary_metrics.csv`, chọn:

- best per family (LR, RF, ET, XGB, LGBM, CatBoost, MLP)
- best per variant × feature_set
- top-3 theo AUC mean
- ensemble nếu có (Đợt 3)

Ghi `results/p8_paper_tables/p8_candidates.json` với lý do chọn.

**Bước 2 — Refit trên dev, đánh giá test (một lần).**

```python
manifest = load_split_manifest(cfg.base.splits.manifest_path)
assert manifest.dev_feature_hashes_sha256 == recompute_dev_sha(dev_df)
assert manifest.test_feature_hashes_sha256 == recompute_test_sha(test_df)
```

Refit với params đã chọn trên dev, nhưng **không** dùng chung một fit cho mọi
mục đích:

- Metric thường (AUC, ECE…): fit trên toàn bộ dev là đủ, miễn là test chưa từng
  được dùng để chọn params.
- Conformal: dùng triple split trên dev (fit/cal/conf) như V1; quantile từ conf,
  coverage báo trên test. Không được fit lại trên test.
- Calibration: calibrator fit trên dev-cal, đánh giá trên test.

Ghi rõ trong caption: "final models refit on the development cohort; the locked
test set was evaluated once".

**Bước 3 — Bảng và hình.**

- `p8_main_results.csv`: model × variant × feature_set × metric, kèm CI bootstrap
  (10,000 resample, stratified by target).
- `p8_pairwise_tests.csv`: DeLong cho AUC, McNemar cho accuracy ở threshold 0.5,
  Nadeau–Bengio corrected t-test cho CV.
- `p8_subgroup_results.csv`: sex × age_band × bp_group, đủ 3 trục.
- `p8_conformal_holdout.csv`: coverage marginal + Mondrian, set size, singleton.
- `p8_calibration_holdout.csv`: ECE, MCE, slope, intercept theo nhóm.
- `p8_dca.csv`: net benefit tại threshold grid 0.05–0.50.

#### 2.4.3 API

```python
def run_p8_paper_assets(
    *,
    config: BenchmarkConfig | None = None,
    config_dir: str | Path = "configs",
    data_path: str | Path | None = None,
    candidates: Sequence[str] | None = None,   # None -> auto từ P1
    variants: Sequence[VariantName] = ("RAW", "CLEAN"),
    feature_sets: Sequence[FeatureSetType] = ("raw_only", "engineered"),
    confirm_holdout: bool = False,             # phải True mới chạy
) -> dict[str, Any]:
```

`confirm_holdout=False` → raise `RuntimeError("Holdout evaluation requires
--confirm-holdout; this is a one-shot resource.")`. CLI thêm flag tương ứng.
Đây là "khóa một lần" có chủ đích, tránh vô tình chạy test nhiều lần trong lúc
debug.

#### 2.4.4 Test

```python
def test_p8_requires_explicit_holdout_confirmation() -> None:
    with pytest.raises(RuntimeError, match="confirm-holdout"):
        run_p8_paper_assets(confirm_holdout=False)


def test_p8_checks_manifest_hash(tmp_path, monkeypatch) -> None:
    # sửa manifest hash -> phải raise AssertionError
```

> Chi tiết bảng/hình của P8 nằm ở Đợt 8 (mục 10). Mục 2.4 chỉ sửa **tính hợp
> lệ** của việc đánh giá holdout; mục 10 sửa **định dạng và phạm vi** báo cáo.

#### 2.4.5 AC

- [ ] P8 từ chối chạy nếu không có `--confirm-holdout`.
- [ ] Manifest hash được verify trước khi predict test.
- [ ] Có đủ 3 trục subgroup.
- [ ] Có DeLong + McNemar + Nadeau–Bengio.
- [ ] Không hardcode `lightgbm`; ứng viên sinh từ P1 summary.

---

## 3. Đợt 1 — Data & feature upgrades `[HIGH]`

Mục tiêu: làm feature set phản ánh đúng sinh lý, nhưng **giữ nguyên định nghĩa
`engineered` cũ** để mọi so sánh với P0/P1 cũ vẫn hợp lệ. Mọi thứ mới nằm trong
`engineered_extended`.

### 3.1 V5a — Cờ huyết áp thấp (`is_hypotensive`)

#### 3.1.1 Vấn đề lâm sàng

`compute_bp_stage` gán stage 0 cho mọi trường hợp không đạt ngưỡng tăng huyết áp.
Như vậy `ap_hi = 85, ap_lo = 55` (huyết áp thấp) bị gộp chung nhóm "Normal" với
`ap_hi = 115, ap_lo = 75`. Đây là lỗi diễn giải, không chỉ là lỗi feature: nhóm
`bp_group = Normal` trong P6 sẽ trộn hai quần thể có sinh lý ngược nhau.

Số liệu đã kiểm chứng: tần suất hypotension là **41.1% trên RAW** nhưng **30.5%
trên CLEAN** — chênh lệch lớn vì RAW chứa outlier. Bất kỳ con số nào trích từ
guide mà không ghi variant đều sai.

#### 3.1.2 Định nghĩa

```python
def compute_hypotension_flag(ap_hi: pd.Series, ap_lo: pd.Series) -> pd.Series:
    """ACC/AHA hypotension: SBP < 90 mmHg or DBP < 60 mmHg."""
    flag = (ap_hi < 90) | (ap_lo < 60)
    return flag.astype(np.int64).rename("is_hypotensive")
```

Quy ước: dùng **ngưỡng ACC/AHA**, không tự đặt ngưỡng khác. Nếu muốn sensitivity,
thêm biến thể ngưỡng trong config và báo cáo riêng, không đổi định nghĩa chính.

#### 3.1.3 Thêm vào đâu

- **Không** thêm vào `ENGINEERED_FEATURE_COLUMNS` (giữ nguyên schema cũ).
- Thêm vào `_ENGINEERED_EXTENDED_EXTRA_COLUMNS`.
- `bp_stage` giữ nguyên 0–4. Ghi chú trong docstring: "stage 0 includes
  hypotension; use `is_hypotensive` to separate it".
- `SUBGROUP_COLUMNS` giữ nguyên (`sex`, `age_band`, `bp_group`); **không** thêm
  `bp_group` mới, tránh phá P6 cũ. Nếu muốn phân tích hypotension như subgroup,
  thêm trục `hypotension` **optional** trong config `subgroups.extra_columns`,
  mặc định rỗng.

#### 3.1.4 Test

```python
@pytest.mark.parametrize(
    ("ap_hi", "ap_lo", "expected"),
    [(85, 55, 1), (89, 70, 1), (110, 59, 1), (90, 60, 0), (120, 80, 0)],
)
def test_hypotension_flag_boundaries(ap_hi, ap_lo, expected) -> None:
    out = compute_hypotension_flag(pd.Series([ap_hi]), pd.Series([ap_lo]))
    assert int(out.iloc[0]) == expected


def test_bp_stage_unchanged_by_hypotension_flag() -> None:
    """Thêm cờ không được đổi bp_stage hiện có."""
    ...
```

#### 3.1.5 AC

- [ ] Hàm public, có type hints, có test biên.
- [ ] `bp_stage` không đổi giá trị trên toàn bộ 70k rows (test so sánh với
      implementation cũ hoặc với snapshot P0).
- [ ] `engineered` feature list không đổi (test độ dài + thứ tự cột).
- [ ] Báo cáo P0 có thêm dòng `hypotension_rate` cho từng variant.

### 3.2 V5b — Feature set `engineered_extended`

#### 3.2.1 Danh sách cột

```python
_ENGINEERED_EXTENDED_EXTRA_COLUMNS: tuple[str, ...] = (
    "is_hypotensive",
    "risk_factor_count",
    "age_bmi",
)

ENGINEERED_EXTENDED_FEATURE_COLUMNS: tuple[str, ...] = (
    *ENGINEERED_FEATURE_COLUMNS,
    *_ENGINEERED_EXTENDED_EXTRA_COLUMNS,
)
```

Định nghĩa từng feature và lý do lâm sàng (phải đưa vào paper supplementary):

| Feature | Công thức | Lý do | Hướng kỳ vọng |
|---|---|---|---|
| `is_hypotensive` | `(ap_hi < 90) or (ap_lo < 60)` | Tách quần thể huyết áp thấp khỏi "normal" | Không rõ (U-shape) → monotonic = 0 |
| `risk_factor_count` | `smoke + alco + (cholesterol > 1) + (gluc > 1) + (active == 0)` | Gộp yếu tố nguy cơ hành vi/chuyển hóa thành gánh nặng tích lũy | +1 |
| `age_bmi` | `age_years * bmi / 100` | Tương tác tuổi–BMI, chuẩn hóa thang đo | +1 (yếu) |

**Không** thêm `map_bp × cholesterol` dù guide gợi ý: trên CLEAN tương quan chỉ
0.285, và trên RAW là 0.14; phần lớn "interaction mạnh" trong guide là artifact
của outlier RAW. Nếu vẫn muốn thử, để trong ablation riêng và báo cáo là negative
result nếu không tăng AUC.

#### 3.2.2 Sửa `src/features/engineering.py`

```python
if self.feature_set == "engineered_extended":
    base = self._engineer_base(df)          # tách hàm dùng chung
    base["is_hypotensive"] = compute_hypotension_flag(df["ap_hi"], df["ap_lo"])
    base["risk_factor_count"] = (
        df["smoke"].to_numpy(np.int64)
        + df["alco"].to_numpy(np.int64)
        + (df["cholesterol"].to_numpy(np.int64) > 1).astype(np.int64)
        + (df["gluc"].to_numpy(np.int64) > 1).astype(np.int64)
        + (df["active"].to_numpy(np.int64) == 0).astype(np.int64)
    )
    base["age_bmi"] = df["age_years"].to_numpy(float) * base["bmi"].to_numpy(float) / 100.0
    return base.loc[:, list(ENGINEERED_EXTENDED_FEATURE_COLUMNS)].copy()
```

Refactor nhẹ: tách phần tính `bmi/map/pulse/ratio/stage/metabolic_load` thành
`_engineer_base(df) -> pd.DataFrame` để `engineered` và `engineered_extended`
dùng chung, tránh lệch công thức. Đây là refactor nội bộ, không đổi output.

`get_feature_names_out` phải trả đúng cột cho cả 3 set. Viết theo dict:

```python
_FEATURE_SET_COLUMNS: dict[str, tuple[str, ...]] = {
    "raw_only": RAW_FEATURE_COLUMNS,
    "engineered": ENGINEERED_FEATURE_COLUMNS,
    "engineered_extended": ENGINEERED_EXTENDED_FEATURE_COLUMNS,
}
```

#### 3.2.3 `src/core/constants.py`

Thêm:

```python
CONTINUOUS_ENGINEERED_EXTENDED_COLUMNS = (
    *CONTINUOUS_ENGINEERED_COLUMNS,
    "risk_factor_count",
    "age_bmi",
)
BINARY_ENGINEERED_EXTENDED_COLUMNS = (*BINARY_COLUMNS, "is_hypotensive")
```

Lưu ý: `risk_factor_count` là biến đếm 0–5, có thể coi là continuous (scale cho
linear) hoặc ordinal (tree). Chọn continuous để đơn giản; ghi rõ trong data card.

#### 3.2.4 `src/core/types.py`

```python
FeatureSetType = Literal["raw_only", "engineered", "engineered_extended"]
VariantName = Literal["RAW", "CLEAN", "CLEAN_WIDE", "CLEAN_REPAIR", "CLEAN_QUANTILE_P4", "CLEAN_STRICT_AHA"]
```

Mở rộng `VariantName` sẽ làm mypy báo lỗi ở những nơi `if variant == "CLEAN"`.
Phải sửa hết:

```bash
grep -rn 'variant == "CLEAN"' src tests
```

Đặc biệt `p3_calibration.py` có `if variant == "CLEAN" and fold_idx == 0`. Đổi
thành `if variant == active_variants[0] ...` hoặc bỏ điều kiện variant và lấy
subgroup cho mọi variant, ghi rõ trong output.

#### 3.2.5 Monotonic constraints

Trong `src/models/registry.py`, bảng constraint phải cover feature mới:

```python
_MONOTONIC_CONSTRAINTS: dict[str, dict[str, int]] = {
    "engineered": {
        # tăng risk
        "age_years": 1, "ap_hi": 1, "ap_lo": 1, "bmi": 1, "cholesterol": 1,
        "gluc": 1, "smoke": 1, "bp_stage": 1, "metabolic_load": 1,
        "map_bp": 1, "pulse_pressure": 1,
        # giảm risk
        "active": -1,
        # không ép hướng
        "gender": 0, "height": 0, "weight": 0, "alco": 0, "bp_ratio": 0,
    },
    "engineered_extended": {
        ...,
        "is_hypotensive": 0,       # U-shape, không ép hướng
        "risk_factor_count": 1,
        "age_bmi": 1,
    },
}
```

Cập nhật `configs/c3_experiments.yaml` tương ứng:

```yaml
monotonic_constraints:
  increasing:
    - ap_hi
    - ap_lo
    - age_years
    - cholesterol
    - gluc
    - bmi
    - map_bp
    - pulse_pressure
    - smoke
    - bp_stage
    - metabolic_load
  decreasing:
    - active
```

Nếu thiếu key, hàm build phải **raise** chứ không silently để 0 — nếu không,
feature mới sẽ âm thầm không có constraint và ablation "monotonic" sẽ sai.

**Một nguồn sự thật:** `configs/c3_experiments.yaml` là nguồn chính cho C3;
bảng `_MONOTONIC_CONSTRAINTS` chỉ là default cho P1/P5. Hai nguồn phải khớp nhau,
kiểm tra bằng test:

```python
def test_monotonic_config_matches_default_table() -> None:
    cfg = load_c3_config("configs/c3_experiments.yaml")
    expected = {**{f: 0 for f in ENGINEERED_FEATURE_COLUMNS},
                **{f: 1 for f in cfg.monotonic_constraints.increasing},
                **{f: -1 for f in cfg.monotonic_constraints.decreasing}}
    assert expected == _MONOTONIC_CONSTRAINTS["engineered"]
```

Nếu muốn thêm `smoke`, `bp_stage`, `metabolic_load` vào constraint, phải thêm
vào YAML trước; không được chỉ sửa bảng.

#### 3.2.6 Test

```python
def test_engineered_extended_superset_of_engineered() -> None:
    X = make_raw_frame(n=100)
    out_eng = ClinicalFeatureEngineer("engineered").transform(X)
    out_ext = ClinicalFeatureEngineer("engineered_extended").transform(X)
    assert list(out_eng.columns) == list(ENGINEERED_FEATURE_COLUMNS)
    assert list(out_ext.columns) == list(ENGINEERED_EXTENDED_FEATURE_COLUMNS)
    pd.testing.assert_frame_equal(out_ext[list(out_eng.columns)], out_eng)


def test_risk_factor_count_range() -> None:
    ...
    assert out["risk_factor_count"].between(0, 5).all()


def test_monotonic_constraints_cover_all_features() -> None:
    for fs, cols in FEATURE_SET_COLUMNS.items():
        if fs == "raw_only":
            continue
        assert set(cols) == set(MONOTONIC_CONSTRAINTS[fs])
```

#### 3.2.7 Config

`configs/models.yaml`:

```yaml
feature_sets:
  - raw_only
  - engineered
  - engineered_extended
```

#### 3.2.8 AC

- [ ] 3 feature set hoạt động end-to-end trong `build_model_pipeline`.
- [ ] `engineered` output giống hệt trước khi sửa (regression test snapshot).
- [ ] `engineered_extended` là superset theo thứ tự cột.
- [ ] Monotonic constraint coverage test pass.
- [ ] Data card liệt kê feature mới + công thức + hướng kỳ vọng.

### 3.3 V5c — Scaler cấu hình được

#### 3.3.1 Vấn đề

`build_preprocessing_pipeline` hardcode `StandardScaler()` cho mọi model family
`linear`. Với `ap_hi/ap_lo` có outlier nặng ở RAW (giá trị 0, 1, 8020…), mean/std
bị kéo lệch; `RobustScaler` (median/IQR) thường ổn định hơn. Đây là giả thuyết
cần test, không phải chân lý.

#### 3.3.2 Thiết kế

```python
def build_preprocessing_pipeline(
    feature_set: FeatureSetType = "engineered",
    *,
    model_family: ModelFamily = "linear",
    scale_numeric: bool | None = None,
    one_hot_categorical: bool | None = None,
    scaler: Literal["standard", "robust", "none"] = "standard",
) -> Pipeline:
```

```python
if use_scaling:
    if scaler == "standard":
        num_step = StandardScaler()
    elif scaler == "robust":
        num_step = RobustScaler(quantile_range=(5.0, 95.0))
    elif scaler == "none":
        num_step = "passthrough"
    else:
        raise ValueError(f"Unsupported scaler={scaler!r}")
    transformers.append(("num", num_step, continuous_cols))
```

Truyền `scaler` xuyên qua `build_model_pipeline` và `wrap_with_preprocessing`.
Config `configs/models.yaml`:

```yaml
preprocessing:
  scaler: standard          # standard | robust | none
  scaler_sensitivity: [standard, robust]   # chạy ở P1 sensitivity, không trộn bảng chính
```

#### 3.3.3 Test

```python
def test_robust_scaler_is_fold_safe() -> None:
    """Scaler statistics phải fit trên train fold, không phải toàn bộ dev."""
    ...

def test_scaler_none_keeps_raw_scale() -> None:
    ...
```

#### 3.3.4 AC

- [ ] `scaler` có trong config schema và được log vào provenance.
- [ ] P1 chạy được cả `standard` và `robust`; bảng chính dùng một giá trị đã
      chốt trước khi xem test, bảng sensitivity lưu riêng.
- [ ] Không có scaler nào được fit ngoài Pipeline.

### 3.4 V7 — Variant mới: quantile và AHA-strict

#### 3.4.1 Vấn đề

`configs/clean_thresholds.yaml` chỉ có ngưỡng cố định. Guide đề xuất
`CLEAN_QUANTILE_P4` nhưng con số "18.4% removed" trong guide **sai**: chạy lại
cho 12.7% trên RAW. Phải implement đúng và ghi lại số thật.

#### 3.4.2 Schema mở rộng

```yaml
clean_primary:
  mode: absolute        # absolute | quantile
  ...

sensitivity_variants:
  - name: CLEAN_QUANTILE_P4
    description: "Quantile bounds for listed columns; unlisted columns keep primary absolute bounds"
    mode: quantile
    quantiles:
      ap_hi: [0.025, 0.975]
      ap_lo: [0.025, 0.975]
      height: [0.01, 0.99]
      weight: [0.01, 0.99]
    require_ap_hi_gt_ap_lo: true
    min_pulse_pressure: 10

  - name: CLEAN_STRICT_AHA
    description: "AHA stage-1 threshold bounds: SBP 90-180, DBP 60-120"
    mode: absolute
    ap_hi_min: 90
    ap_hi_max: 180
    ap_lo_min: 60
    ap_lo_max: 120
    require_ap_hi_gt_ap_lo: true
    min_pulse_pressure: 10
    height_min: 120
    height_max: 220
    weight_min: 30.0
    weight_max: 200.0
```

`CLEAN_STRICT_AHA` đã kiểm chứng: giữ **68,565** rows so với CLEAN hiện tại
**68,584**; chỉ 2 rows AHA-only và 21 rows CLEAN-only. Vì khác biệt quá nhỏ,
variant này **không** đáng làm main analysis; dùng làm robustness check và ghi
rõ "gần như trùng CLEAN".

#### 3.4.3 `get_clean_mask` hỗ trợ quantile

`CleanThresholds` (trong `src/core/config_schema.py`, re-export ở
`src/data/variants.py`) thêm:

```python
mode: Literal["absolute", "quantile"] = "absolute"
quantiles: dict[str, tuple[float, float]] | None = None
```

`CleanThresholds.from_dict` (được gọi trong `load_benchmark_config`) parse
`mode` và `quantiles` từ YAML; nếu `mode="quantile"` mà `quantiles` rỗng → raise
lúc load config, không đợi đến lúc chạy.

```python
def get_clean_mask(
    df_raw: pd.DataFrame,
    thresholds: CleanThresholds,
    *,
    quantile_bounds: dict[str, tuple[float, float]] | None = None,
) -> pd.Series:
    mask = pd.Series(True, index=df_raw.index)
    for col in ("ap_hi", "ap_lo", "height", "weight"):
        lo, hi = _resolve_bounds(col, thresholds, quantile_bounds, df_raw)
        mask &= df_raw[col].between(lo, hi)
    ...
```

Quan trọng: quantile phải tính **trên RAW đã dedup**, không tính trên dev/test
riêng lẻ (nếu không, ngưỡng khác nhau giữa các split → leakage mềm). Ghi rõ:
"quantile bounds computed once on the deduplicated RAW cohort, then applied
identically to dev and test".

Cách thực thi: tính bounds **một lần** trong `run_p0_audit` (trên `df_raw` đầy
đủ), lưu `results/p0_audit/variant_bounds.json`, rồi truyền bounds đó vào
`build_variant_dataframe` cho mọi phase. Không để `get_clean_mask` tự tính
quantile từ `df` truyền vào, vì dev/test sẽ ra ngưỡng khác nhau. Nếu muốn API
tiện dụng, cho `get_clean_mask` nhận `quantile_bounds` đã resolve sẵn và raise
nếu `mode="quantile"` mà không có bounds.

#### 3.4.4 `build_variant_dataframe`

Hiện chỉ nhận `RAW`/`CLEAN`; mở rộng để nhận mọi variant name trong config:

```python
def build_variant_dataframe(
    df_original: pd.DataFrame,
    variant: VariantName,
    *,
    thresholds: CleanThresholds | None = None,
    sensitivity_variants: dict[str, CleanThresholds] | None = None,
) -> pd.DataFrame:
```

hoặc tách `build_named_variant(df_raw, spec: CleanThresholds)` và để pipeline
resolve spec từ config. Cách thứ hai sạch hơn: `load_dev_cohort` nhận variant
name, tra config, gọi builder.

#### 3.4.5 Test

```python
def test_quantile_bounds_are_computed_on_raw_not_split() -> None:
    """Cùng một row phải được giữ/loại giống nhau ở dev và test."""
    ...

def test_strict_aha_row_counts_match_audit() -> None:
    """Regression: CLEAN_STRICT_AHA = 68,565 rows trên dataset đầy đủ."""
    # test này cần data thật -> đánh dấu @pytest.mark.integration
```

#### 3.4.6 AC

- [ ] `CLEAN_QUANTILE_P4` và `CLEAN_STRICT_AHA` build được.
- [ ] Số rows removed khớp audit mới (12.7% cho quantile; 68,565 cho AHA).
- [ ] Quantile tính một lần trên RAW, có test chứng minh dev/test nhất quán.
- [ ] Bảng sensitivity có `target_balance_delta` (xem 3.5).

### 3.5 V7b — `target_balance_delta` và bảng variant summary

#### 3.5.1 Vấn đề

`compute_anomaly_breakdown` báo số rows removed nhưng **không** báo target rate
của phần bị loại. Đây là thông tin then chốt: CLEAN loại 1.99% rows nhưng nhóm bị
loại có CVD rate **74.57%** so với **49.48%** của nhóm giữ lại — tức filter không
trung tính, nó loại chủ yếu bệnh nhân nặng. Nếu không báo, reviewer sẽ hỏi.

#### 3.5.2 Hàm mới

```python
def compute_variant_summary(
    df_original: pd.DataFrame,
    variants: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """One row per variant: n_rows, removed, removed_pct, target_rate, delta_pp."""
    base_rate = float(df_original[TARGET_COL].mean())
    rows = []
    for name, frame in variants.items():
        rate = float(frame[TARGET_COL].mean())
        rows.append({
            "variant": name,
            "n_rows": len(frame),
            "n_removed": len(df_original) - len(frame),
            "removed_pct": round(100 * (1 - len(frame) / len(df_original)), 2),
            "target_rate": round(rate, 4),
            "target_balance_delta_pp": round(100 * (rate - base_rate), 2),
        })
    return pd.DataFrame(rows)
```

Bổ sung vào `compute_anomaly_breakdown`:

```python
"removed_target_rate": ...,
"retained_target_rate": ...,
"target_balance_delta_pp": ...,
```

cho từng variant, không chỉ CLEAN.

#### 3.5.3 AC

- [ ] `results/p0_audit/variant_summary.csv` tồn tại.
- [ ] Mọi bảng so sánh variant trong paper có cột `target_balance_delta_pp`.
- [ ] Data card có cảnh báo: "CLEAN removes disproportionately high-risk rows".

---

## 4. Đợt 2 — Metrics & significance `[HIGH]`

Mục tiêu: mọi bảng paper có đủ metric mà reviewer Q3/Q4 sẽ hỏi, và mọi so sánh
model có test thống kê đúng.

### 4.1 MCE (Maximum Calibration Error)

#### 4.1.1 Vì sao cần

ECE là trung bình có trọng số; một nhóm nhỏ bị lệch nặng có thể bị pha loãng.
MCE = max |accuracy − confidence| trên các bin, phơi bày đúng điểm xấu nhất — đặc
biệt quan trọng khi paper tuyên bố "well calibrated" cho toàn bộ dải nguy cơ.

#### 4.1.2 Code

```python
def maximum_calibration_error(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 15,
    strategy: BinningStrategy = "adaptive",
    min_bin_size: int = 30,
) -> float:
    """Max absolute calibration gap over bins with at least ``min_bin_size`` rows."""
    y = ensure_binary_labels(y_true).astype(np.float64)
    p = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    if y.size == 0:
        return 0.0

    if strategy == "adaptive":
        order = np.argsort(p, kind="stable")
        splits = np.array_split(order, min(n_bins, y.size))
        bins = [idx for idx in splits if idx.size >= min_bin_size]
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bins = []
        for i in range(n_bins):
            low, high = edges[i], edges[i + 1]
            sel = (p >= low) & (p <= high) if i == n_bins - 1 else (p >= low) & (p < high)
            idx = np.flatnonzero(sel)
            if idx.size >= min_bin_size:
                bins.append(idx)

    if not bins:
        return float("nan")   # không đủ dữ liệu để ước lượng MCE
    gaps = [abs(float(y[idx].mean()) - float(p[idx].mean())) for idx in bins]
    return float(max(gaps))
```

Ghi chú: `min_bin_size=30` tránh MCE bị chi phối bởi bin 2–3 điểm. Phải ghi
trong caption: "MCE with adaptive bins, minimum 30 observations per bin".

### 4.2 Calibration slope & intercept

#### 4.2.1 Định nghĩa

Fit logistic regression `y ~ a + b * logit(p)` trên predictions. Lý tưởng:
`a = 0`, `b = 1`. Slope < 1 → over-confident; slope > 1 → under-confident.
Đây là metric chuẩn trong TRIPOD và được reviewer calibration rất hay hỏi.

#### 4.2.2 Code

```python
def calibration_slope_intercept(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Fit y ~ a + b*logit(p) and return slope b, intercept a."""
    from sklearn.linear_model import LogisticRegression

    y = ensure_binary_labels(y_true)
    p = np.clip(to_positive_probs(y_prob), eps, 1.0 - eps)
    logit = np.log(p / (1.0 - p)).reshape(-1, 1)

    if np.unique(y).size < 2:
        return {"calibration_slope": float("nan"), "calibration_intercept": float("nan")}

    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    model.fit(logit, y)
    return {
        "calibration_slope": float(model.coef_[0, 0]),
        "calibration_intercept": float(model.intercept_[0]),
    }
```

`penalty=None` yêu cầu sklearn ≥ 1.2; nếu repo pin bản cũ, dùng `penalty="l2",
C=1e12` và ghi chú. Kiểm tra `requirements.txt` trước khi code.

### 4.3 Decision Curve Analysis (DCA)

#### 4.3.1 Công thức

Với threshold probability `p_t`:

```
NB_model(p_t) = TP/N − FP/N × p_t/(1 − p_t)
NB_all(p_t)   = prevalence − (1 − prevalence) × p_t/(1 − p_t)
NB_none       = 0
```

#### 4.3.2 Code

```python
def decision_curve(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Net benefit across threshold probabilities for model, treat-all, treat-none."""
    y = ensure_binary_labels(y_true)
    p = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    n = y.size
    prevalence = float(y.mean())
    grid = np.arange(0.01, 0.51, 0.01) if thresholds is None else np.asarray(thresholds)

    rows = []
    for pt in grid:
        pred = (p >= pt).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        w = pt / (1.0 - pt)
        rows.append({
            "threshold": float(pt),
            "net_benefit_model": tp / n - (fp / n) * w,
            "net_benefit_all": prevalence - (1.0 - prevalence) * w,
            "net_benefit_none": 0.0,
        })
    return pd.DataFrame(rows)
```

DCA chỉ có ý nghĩa nếu prevalence hợp lý; dataset 50/50 nên `treat-all` sẽ rất
mạnh ở threshold thấp. Ghi rõ điều này khi diễn giải — đây là điểm reviewer có
thể bắt lỗi nếu paper so sánh DCA với dữ liệu cân bằng nhân tạo.

### 4.4 DeLong test cho AUC

#### 4.4.1 Vì sao

So sánh AUC của hai model trên **cùng test set** cần DeLong (hoặc paired
bootstrap). So sánh AUC trung bình qua CV mà không test là thiếu sót phổ biến.

#### 4.4.2 Implementation (fast DeLong, Sun & Xu)

```python
def _midrank(x: NDArray[np.float64]) -> NDArray[np.float64]:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(N, dtype=np.float64)
    out[J] = T
    return out


def _fast_delong(
    preds: NDArray[np.float64], y: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return AUC vector and covariance matrix; preds shape (k, n)."""
    m = int((y == 1).sum())
    n = int((y == 0).sum())
    k = preds.shape[0]
    pos = preds[:, y == 1]
    neg = preds[:, y == 0]

    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(np.concatenate([pos[r], neg[r]]))

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, np.atleast_2d(cov)


def delong_roc_test(
    y_true: ArrayLike,
    prob_a: ArrayLike,
    prob_b: ArrayLike,
) -> dict[str, float]:
    """Two-sided DeLong test for AUC(A) - AUC(B)."""
    y = ensure_binary_labels(y_true)
    preds = np.vstack([
        np.clip(to_positive_probs(prob_a), 0, 1),
        np.clip(to_positive_probs(prob_b), 0, 1),
    ])
    aucs, cov = _fast_delong(preds, y)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
                "delta": float(aucs[0] - aucs[1]), "z": 0.0, "p_value": 1.0}
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2.0 * float(stats.norm.sf(abs(z)))
    return {
        "auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
        "delta": float(aucs[0] - aucs[1]), "z": float(z), "p_value": p,
    }
```

Test đối chiếu: so sánh với implementation chậm (tính AUC bằng U-statistic) trên
dữ liệu nhỏ, sai số < 1e-10. Nếu `scipy` có sẵn, có thể cross-check với
`scipy.stats.mannwhitneyu` cho trường hợp một model (AUC = U/(m·n)).

### 4.5 McNemar test

```python
def mcnemar_test(
    y_true: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    *,
    exact: bool = False,
) -> dict[str, float]:
    """McNemar test on discordant pairs at a fixed decision threshold."""
    y = ensure_binary_labels(y_true)
    a = np.asarray(pred_a, dtype=np.int64)
    b = np.asarray(pred_b, dtype=np.int64)
    correct_a = a == y
    correct_b = b == y
    n01 = int((~correct_a & correct_b).sum())   # A sai, B đúng
    n10 = int((correct_a & ~correct_b).sum())   # A đúng, B sai
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "statistic": 0.0, "p_value": 1.0}
    if exact:
        p = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)
        return {"n01": n01, "n10": n10, "statistic": float(n01), "p_value": p}
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)   # continuity corrected
    p = float(stats.chi2.sf(stat, df=1))
    return {"n01": n01, "n10": n10, "statistic": float(stat), "p_value": p}
```

McNemar chỉ dùng ở threshold 0.5 (hoặc threshold đã chốt trước). Không được thử
nhiều threshold rồi chọn cái cho p nhỏ nhất.

### 4.6 Audit Nadeau–Bengio hiện có

`nadeau_bengio_corrected_ttest` đã dùng đúng dạng:

```
SE = sqrt( (1/n + n_test/n_train) * var(d) )
```

với `n = số fold`, `test_ratio = n_test/n_train`. Ba điều cần sửa/bổ sung:

1. **Truyền `test_ratio` đúng**: hiện mặc định 0.2, nhưng nếu `n_folds=5` thì
   `n_test/n_train = 0.25`. Phải suy ra từ `n_folds`: `test_ratio = 1/n_folds`.
   Nếu để 0.2, p-value hơi anti-conservative.
2. **Tính trên per-seed mean** hay per-fold? Với repeated CV, dùng tất cả
   `k×r` fold differences và `n = k×r`; correction vẫn `n_test/n_train`. Ghi rõ
   trong docstring.
3. **Báo effect size + CI**, không chỉ p-value. Thêm `mean_difference_ci_low/high`
   bằng bootstrap trên các differences.

```python
def nadeau_bengio_corrected_ttest(
    score_differences: NDArray[np.float64],
    *,
    n_folds: int = 5,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    ...
    test_ratio = 1.0 / n_folds
```

Giữ tham số `test_ratio` cho backward compatibility nhưng ưu tiên `n_folds`.

### 4.7 Cluster bootstrap theo seed

#### 4.7.1 Vấn đề

`bootstrap_confidence_interval` resample **fold values** như iid. Với repeated CV,
các fold trong cùng seed tương quan; resample từng fold sẽ làm CI hẹp giả tạo.

#### 4.7.2 Sửa

```python
def cluster_bootstrap_ci(
    df: pd.DataFrame,
    *,
    value_col: str,
    cluster_col: str = "seed",
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Resample whole seeds (clusters), averaging folds within each draw."""
    rng = np.random.default_rng(seed)
    clusters = [g[value_col].to_numpy(float) for _, g in df.groupby(cluster_col)]
    k = len(clusters)
    if k < 2:
        return (float("nan"), float("nan"))
    draws = np.empty(n_resamples)
    for b in range(n_resamples):
        pick = rng.integers(0, k, size=k)
        draws[b] = np.mean([clusters[i].mean() for i in pick])
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(draws, [alpha, 1 - alpha])
    return float(lo), float(hi)
```

Dùng hàm này trong `summarize_repeated_cv_metrics` khi `per_fold_df` có cột
`seed`; fallback về bootstrap cũ nếu không có. Ghi rõ method trong output:
`ci_method: "cluster_bootstrap_by_seed"`.

### 4.8 Mở rộng `compute_classification_metrics`

Thêm các key sau (giữ nguyên key cũ):

```python
{
    ...,
    "mce": maximum_calibration_error(...),
    **calibration_slope_intercept(...),
    "prevalence": float(y_true_arr.mean()),
    "n_events": int(y_true_arr.sum()),
}
```

`_METRIC_COLS` trong `p1_baselines.py` phải thêm `"mce"`,
`"calibration_slope"`, `"calibration_intercept"`. Nếu không, summary sẽ thiếu cột
dù per-fold có.

### 4.9 Test

```python
def test_mce_geq_ece() -> None:
    """Với cùng binning, MCE >= ECE theo định nghĩa (trừ khi lọc bin nhỏ)."""
    ...

def test_calibration_slope_recovers_one_for_perfect_probs() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, size=50_000)
    y = rng.binomial(1, p)
    out = calibration_slope_intercept(y, p)
    assert abs(out["calibration_slope"] - 1.0) < 0.05
    assert abs(out["calibration_intercept"]) < 0.05

def test_delong_matches_slow_auc_difference() -> None:
    ...

def test_delong_identical_models_gives_p_one() -> None:
    ...

def test_mcnemar_symmetric_counts_gives_p_one() -> None:
    ...

def test_cluster_bootstrap_wider_than_iid_when_seed_effect_exists() -> None:
    ...
```

### 4.10 AC

- [ ] `compute_classification_metrics` trả `mce`, `calibration_slope`,
      `calibration_intercept`, `prevalence`, `n_events`.
- [ ] `p1_summary_metrics.csv` có các cột tương ứng.
- [ ] `delong_roc_test` và `mcnemar_test` public, có test.
- [ ] `nadeau_bengio_corrected_ttest` nhận `n_folds`, mặc định đúng.
- [ ] CI trong mọi summary dùng cluster bootstrap theo seed khi có thể.
- [ ] `docs/METRICS.md` (tạo mới) định nghĩa từng metric + reference công thức.

---

## 5. Đợt 3 — Models & tuning `[HIGH]`

Mục tiêu: (a) search space đủ rộng để không tự tạo "ceiling giả" do model yếu,
(b) ensemble có mặt như một baseline công bằng, (c) monotonic GBDT được kiểm soát
và ablation được.

### 5.1 Search space

#### 5.1.1 Hiện trạng

`build_search_space` chỉ tune 2–3 siêu tham số mỗi model. Với LightGBM/XGBoost,
thiếu `num_leaves`/`min_child_samples`/`subsample`/`colsample_bytree`/`reg_lambda`
khiến model dễ underfit hoặc overfit một cách không kiểm soát. Đây là lý do
chính khiến "ceiling" đo được có thể thấp hơn ceiling thật.

#### 5.1.2 Search space đề xuất

Giữ **cùng budget** (`n_trials=20`, `inner_folds=5`) cho mọi model — đây là quy
tắc integrity, không thương lượng.

| Model | Tham số | Khoảng |
|---|---|---|
| LR | `C` | log-uniform 1e-3 … 1e2 |
| RF / ET | `n_estimators` 200–600, `max_depth` 3–20, `min_samples_leaf` 1–20, `max_features` {sqrt, 0.3, 0.5} | |
| XGBoost | `max_depth` 3–10, `learning_rate` 0.01–0.3 (log), `n_estimators` 200–800, `subsample` 0.6–1.0, `colsample_bytree` 0.6–1.0, `min_child_weight` 1–20 (log), `reg_lambda` 1e-3–10 (log) | |
| LightGBM | `num_leaves` 15–127, `max_depth` 3–12, `learning_rate` 0.01–0.3 (log), `n_estimators` 200–800, `min_child_samples` 5–100, `subsample` 0.6–1.0, `colsample_bytree` 0.6–1.0, `reg_lambda` 1e-3–10 (log) | |
| CatBoost | `depth` 3–8, `learning_rate` 0.01–0.3 (log), `iterations` 200–800, `l2_leaf_reg` 1e-3–10 (log) | |
| MLP | `hidden_layer_sizes` {64, 64-32, 128-64}, `alpha` 1e-5–1e-1 (log), `learning_rate_init` 1e-4–1e-2 (log) | |

Ghi chú:

- `n_estimators` là budget cố định theo trial; **không** dùng early stopping
  trong tuning vì early stopping tạo budget khác nhau giữa các trial.
- Với MLP, đặt `early_stopping=False` để kết quả tất định; nếu bật, phải ghi rõ
  và dùng `validation_fraction` cố định.
- Không tune `class_weight` vì dataset gần 50/50; thêm sẽ làm phức tạp mà không
  có lợi ích rõ ràng.

#### 5.1.3 Code

Mở rộng `build_search_space` theo bảng trên. Giữ key `lr` cho
XGB/LGBM/CatBoost để `resolve_best_params` hiện có vẫn chạy; hoặc đổi hẳn sang
`learning_rate` và xóa nhánh rename — cách sau sạch hơn nhưng phải sửa test.

Khuyến nghị: đổi sang `learning_rate` trực tiếp, xóa `resolve_best_params` rename,
cập nhật `test_models_and_tuning.py`.

### 5.2 Ensemble

#### 5.2.1 Vì sao cần

Nếu paper chỉ báo cáo single models, reviewer sẽ hỏi "ensemble có tốt hơn
không?". Câu trả lời phải là một con số, không phải "we did not try".

#### 5.2.2 Soft voting (main)

```python
class SoftVotingEnsemble(BaseEstimator, ClassifierMixin):
    """Average predicted probabilities of heterogeneous fitted pipelines."""

    def __init__(
        self,
        estimators: list[tuple[str, BaseEstimator]],
        weights: list[float] | None = None,
    ) -> None:
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.fitted_ = [(name, clone(est).fit(X, y)) for name, est in self.estimators]
        return self

    def predict_proba(self, X):
        probs = np.zeros((len(X), 2), dtype=float)
        total = 0.0
        for i, (_, est) in enumerate(self.fitted_):
            w = 1.0 if self.weights is None else float(self.weights[i])
            probs += w * to_binary_prob_matrix(est.predict_proba(X))
            total += w
        return probs / total

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)
```

Quan trọng: base estimators phải là **Pipeline đã có preprocessing**, và mỗi
base estimator nhận `clf_params` đã tune riêng. Ensemble không tune thêm.

#### 5.2.3 Cấu hình

`configs/models.yaml`:

```yaml
ensembles:
  soft_vote_3:
    enabled: true
    members: [lightgbm, catboost, logistic_regression]
    weights: null          # equal weights
  soft_vote_5:
    enabled: false         # chỉ bật nếu thời gian cho phép
    members: [lightgbm, catboost, xgboost, extra_trees, logistic_regression]
```

`ModelsConfig` thêm field `ensembles: dict[str, EnsembleConfig]`;
`_load_models_config` parse `raw.get("ensembles", {})`. `enabled_model_names()`
trả cả ensemble names đã `enabled=True`; `build_model_pipeline` phân nhánh:

```python
if model_name in cfg.models.ensembles:
    members = [...]
    estimators = [
        (m, build_model_pipeline(m, feature_set, seed=seed, model_family=..., clf_params=params[m]))
        for m in members
    ]
    return SoftVotingEnsemble(estimators, weights=...)
```

Lưu ý kiến trúc: `build_model_pipeline` hiện nhận `model_family` và `clf_params`
cho một model. Với ensemble, cần truyền `clf_params_by_model: dict[str, dict]`.
Thêm tham số optional, không phá call site cũ.

#### 5.2.4 Stacking (optional, chỉ nếu có thời gian)

Không dùng `sklearn.StackingClassifier` trực tiếp vì `cv` của nó không nhận
group hash → meta-features có thể bị leak giữa các bản ghi trùng feature. Nếu làm,
tự implement:

1. Với mỗi outer-train fold, sinh OOF predictions bằng `generate_grouped_cv_folds`.
2. Fit meta-learner (LR) trên OOF.
3. Fit base models trên toàn outer-train, predict meta-features cho outer-val.

Nếu không làm, ghi trong limitations: "stacking not evaluated; soft voting used
as ensemble baseline". Đây là câu trả lời trung thực, không phải điểm trừ nặng.

### 5.3 Monotonic GBDT

#### 5.3.1 Hiện trạng

`build_monotonic_gbdt` đã có nhưng cần kiểm tra:

- Constraint vector phải khớp **thứ tự cột sau preprocessing**. Với tree family,
  preprocessing là passthrough nên thứ tự = `ENGINEERED_FEATURE_COLUMNS`. Với
  `engineered_extended`, phải dùng list mới.
- XGBoost nhận `monotone_constraints` dạng tuple; CatBoost nhận list; LightGBM
  nhận list. Hiện có thể chỉ hỗ trợ một backend.

#### 5.3.2 Code

```python
# src/core/constants.py
FEATURE_SET_COLUMNS: dict[str, tuple[str, ...]] = {
    "raw_only": RAW_FEATURE_COLUMNS,
    "engineered": ENGINEERED_FEATURE_COLUMNS,
    "engineered_extended": ENGINEERED_EXTENDED_FEATURE_COLUMNS,
}


def monotonic_constraints_for(feature_set: FeatureSetType) -> tuple[int, ...]:
    """Return constraint vector aligned with the feature set's column order."""
    cols = FEATURE_SET_COLUMNS[feature_set]
    return tuple(MONOTONIC_CONSTRAINTS[feature_set][c] for c in cols)


def build_monotonic_gbdt(
    backend: Literal["lightgbm", "xgboost", "catboost"],
    feature_set: FeatureSetType,
    *,
    seed: int,
    clf_params: dict[str, Any] | None = None,
) -> BaseEstimator:
    constraints = monotonic_constraints_for(feature_set)
    ...
```

Nếu một feature không có trong bảng constraint → `KeyError` với message rõ ràng.
Đây là fail-fast có chủ đích.

#### 5.3.3 Ablation

P5 phải so sánh:

| Arm | Mô tả |
|---|---|
| `gbdt_unconstrained` | LightGBM tuned, không constraint |
| `gbdt_monotonic` | cùng params, constraint theo bảng |
| `gbdt_monotonic_ext` | constraint + `engineered_extended` |

Báo cáo ΔAUC, ΔECE, ΔBrier kèm CI. Nếu monotonic giảm AUC nhưng tăng calibration
hoặc ổn định SHAP, đó là kết quả có giá trị — không được chỉ báo AUC.

### 5.4 Budget parity và logging

#### 5.4.1 Vấn đề

Nếu model A được tune 20 trials còn model B 50 trials, so sánh không công bằng.
Hiện `tuning.n_trials=20` dùng chung, nhưng không có log xác nhận.

#### 5.4.2 Sửa

`tune_model` trả thêm:

```python
{
    ...,
    "n_trials_requested": n_trials,
    "n_trials_completed": len(study.trials),
    "wall_time_s": ...,
    "study_direction": direction,
    "metric": metric,
}
```

P1 lưu `p1_tuned_params.json` với các field này cho từng model. Test:

```python
def test_all_models_receive_same_trial_budget(...) -> None:
    ...
```

### 5.5 Test

```python
def test_soft_voting_probabilities_average_correctly() -> None:
    # 2 dummy estimators với prob cố định -> mean đúng
    ...

def test_soft_voting_is_leakage_free() -> None:
    # ensemble.fit chỉ nhận X_train; predict trên X_val
    ...

def test_monotonic_constraints_length_matches_features() -> None:
    for fs in ("engineered", "engineered_extended"):
        assert len(monotonic_constraints_for(fs)) == len(FEATURE_SET_COLUMNS[fs])

def test_monotonic_constraint_direction_is_enforced() -> None:
    """Tăng ap_hi (các feature khác cố định) không được làm giảm risk score."""
    ...
```

Test cuối là test hành vi, có thể flaky với tree nhỏ; dùng model đã fit trên
dữ liệu tổng hợp đơn giản và kiểm tra trung bình trên nhiều điểm.

### 5.6 AC

- [ ] Search space mới, có test range hợp lệ.
- [ ] `SoftVotingEnsemble` hoạt động, có trong P1.
- [ ] `monotonic_constraints_for` fail-fast nếu thiếu feature.
- [ ] P5 có 3 arm monotonic như bảng.
- [ ] `p1_tuned_params.json` ghi `n_trials_completed`, `wall_time_s`.
- [ ] Không model nào nhận budget khác model khác.

---

## 6. Đợt 4 — Conformal & selective prediction `[HIGH]`

Mục tiêu: biến C2(b) và C2(c) từ "có code" thành "có bảo đảm kiểm chứng được".

### 6.1 Nguyên tắc nền

1. **Exchangeability**: điểm dùng để tính `q_hat` phải độc lập với mọi thứ đã
   dùng để fit model và calibrator (đã sửa ở V1).
2. **Finite-sample**: dùng đúng công thức
   `q_level = ceil((n+1)(1-alpha))/n`, `method="lower"`. Code hiện tại đã đúng;
   giữ nguyên và thêm test.
3. **Không tune trên test**: mọi lựa chọn method/alpha/score phải chốt trước khi
   nhìn test.
4. **Báo cáo cả thất bại**: nếu coverage nhóm < target, ghi rõ, không chỉ báo
   marginal.

### 6.2 LAC và APS: kiểm chứng độc lập

#### 6.2.1 LAC

Score `s(x, y) = 1 - p̂(y|x)`. Set = `{y : 1 - p̂(y|x) ≤ q_hat}`. Với binary,
set size ∈ {1, 2}, và set = {1} khi `p̂ ≥ 1 - q_hat`.

#### 6.2.2 APS

Score = tổng xác suất các lớp có xác suất cao hơn hoặc bằng lớp thật (cộng dồn
theo thứ tự giảm dần). Code hiện có `_aps_scores`; cần test:

```python
def test_aps_score_includes_true_class_cumulative() -> None:
    probs = np.array([[0.7, 0.2, 0.1]])
    # y=0 -> score = 0.7; y=1 -> 0.9; y=2 -> 1.0
    ...
```

Với binary, APS và LAC thường cho set giống nhau ở phần lớn điểm; paper phải
báo cả hai, không chỉ chọn cái đẹp hơn.

#### 6.2.3 Randomized APS

`randomized=True` cộng `U * p_sorted` để đạt coverage chính xác hơn nhưng làm
set ngẫu nhiên. Nếu dùng, phải:

- Cố định seed.
- Báo coverage trung bình qua nhiều lần lặp randomization (≥ 20) và CI.
- Ghi rõ "randomized APS" trong caption.

Nếu không muốn phức tạp, dùng non-randomized và ghi là "conservative APS".

### 6.3 Mondrian: nhóm nhỏ và fallback

#### 6.3.1 Vấn đề

Với nhóm có `n_g` điểm calibration, finite-sample guarantee yêu cầu
`alpha ≥ 1/(n_g + 1)`. Nếu `n_g < 1/alpha - 1` (ví dụ alpha=0.1 → cần ≥ 9 điểm),
quantile sẽ là 1.0 và set luôn là {0,1} → coverage = 1, set size = 2. Đây là
hành vi **đúng về lý thuyết** nhưng vô dụng về mặt lâm sàng. Phải báo cáo.

#### 6.3.2 Thiết kế

```python
def fit_mondrian_quantiles(
    *,
    y_cal, y_prob_cal, groups_cal, method, alpha,
    randomized: bool = False,
    seed: int = 42,
    min_group_size: int = 50,
    fallback: Literal["marginal", "error"] = "marginal",
) -> tuple[float, dict[int, float], dict[int, str]]:
    """Returns marginal q, per-group q, and per-group status."""
```

- `n_g >= min_group_size` → fit riêng, status `"group"`.
- `n_g < min_group_size` → dùng marginal q, status `"fallback_marginal"`.
- `fallback="error"` → raise, dùng trong test để đảm bảo không im lặng.

Đổi signature từ 2 giá trị (`marginal_q, per_group_q`) sang 3 giá trị sẽ phá
`mondrian_conformal` và P4/P6. Cách ít phá vỡ hơn: trả về dataclass

```python
@dataclass(frozen=True)
class MondrianQuantiles:
    marginal_q: float
    per_group_q: dict[int, float]
    status: dict[int, str]
    n_cal_group: dict[int, int]
```

và cập nhật `mondrian_conformal` dùng `result.per_group_q`. Không dùng tuple
3 phần tử rồi `_` bỏ qua status — status là thông tin bắt buộc phải báo cáo.

Lý do chọn 50: với alpha=0.1, `1/alpha - 1 = 9`; 50 cho quantile ổn định hơn
nhiều và tránh set size luôn = 2. Đây là **design choice**, phải ghi vào paper.
Sensitivity: chạy lại với `min_group_size ∈ {20, 50, 100}` và báo cáo.

#### 6.3.3 Output

`p4_mondrian_conformal.csv` thêm cột:

- `n_cal_group`
- `q_hat_group`
- `status` (`group` / `fallback_marginal`)
- `coverage_gap_vs_target`
- `set_size_delta_vs_marginal`

#### 6.3.4 Label-conditional coverage (khuyến nghị)

Marginal coverage có thể đạt 90% nhưng class 1 chỉ 82% và class 0 đạt 98%.
Thêm trục `label` (Mondrian theo `y`) như một phân tích **bổ sung**, không thay
thế Mondrian theo nhóm nhân khẩu:

```python
for axis in (*cfg.base.subgroups.group_columns, "label"):
    ...
```

Ghi rõ trong paper: "label-conditional coverage reported as a diagnostic; the
primary fairness analysis is Mondrian by sex/age/BP group".

### 6.4 Selective prediction

#### 6.4.1 Hiện trạng

`compute_risk_coverage_curve` và `evaluate_selective_targets` đã có, nhưng:

- Chỉ có `max_prob` và `margin`.
- Chỉ báo "coverage đạt được tại risk target", chưa báo "risk tại coverage cố
  định" — trong lâm sàng, người ta thường muốn "nếu chỉ định 70% bệnh nhân, risk
  là bao nhiêu".
- Chưa so sánh uncertainty ranking với conformal set size.

#### 6.4.2 Bổ sung confidence scores

```python
ConfidenceMethod = Literal["max_prob", "margin", "entropy", "neg_set_size"]

def compute_confidence_scores(y_prob, *, method="max_prob", set_sizes=None):
    p = np.clip(to_positive_probs(y_prob), 0.0, 1.0)
    if method == "max_prob":
        return np.maximum(p, 1.0 - p)
    if method == "margin":
        return np.abs(2.0 * p - 1.0)
    if method == "entropy":
        q = np.clip(p, 1e-12, 1 - 1e-12)
        h = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
        return 1.0 - h          # 1 = chắc chắn, 0 = không chắc
    if method == "neg_set_size":
        if set_sizes is None:
            raise ValueError("set_sizes required for neg_set_size")
        return -np.asarray(set_sizes, dtype=float)
    raise ValueError(...)
```

`compute_risk_coverage_curve` và `evaluate_selective_targets` phải nhận thêm
`set_sizes: ArrayLike | None = None` và truyền xuống
`compute_confidence_scores`. Nếu không, nhánh `neg_set_size` không gọi được từ
pipeline.

#### 6.4.3 Fixed-coverage risk

```python
def risk_at_fixed_coverage(
    y_true, y_prob, *,
    coverages: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    confidence_method: ConfidenceMethod = "max_prob",
) -> pd.DataFrame:
    """Selective risk at pre-specified coverage levels (not the reverse)."""
```

Output: `coverage`, `n_accepted`, `risk`, `accuracy`, `threshold`, `method`.

Báo cả hai chiều:
- `p4_selective_at_risk_target.csv` (hiện có)
- `p4_selective_at_coverage.csv` (mới)

#### 6.4.4 So sánh uncertainty rankings

Bảng:

| Ranking | AURC | Risk@70% | Risk@80% | Risk@90% |
|---|---|---|---|---|
| max_prob | | | | |
| margin | | | | |
| entropy | | | | |
| neg_set_size (LAC 90%) | | | | |
| random (baseline) | | | | |

`random` là baseline quan trọng: nếu model không tốt hơn random, selective
prediction vô nghĩa. Implement bằng cách shuffle confidence với seed cố định,
lặp 100 lần, lấy mean.

#### 6.4.5 Singleton-based selective

Với conformal: chỉ định khi `|C(x)| = 1`, abstain khi `|C(x)| = 2`. Báo:

- `singleton_rate`
- `risk_on_singletons` (error rate trong nhóm singleton)
- `coverage_on_singletons` (fraction singleton sets chứa nhãn thật)

Đây là cách nối C2(b) và C2(c) tự nhiên, và là đóng góp nhỏ có thể kể trong paper.

### 6.5 Cross-check MAPIE

#### 6.5.1 Vấn đề

`cross_check_with_mapie` hiện nhận `cal_df` và `va_df` từ pipeline. Sau V1, phải
truyền `conf_df` (không phải `cal_df`) để MAPIE tính quantile trên cùng dữ liệu.

#### 6.5.2 Code

```python
parity = cross_check_with_mapie(
    pipe, conf_df, y_conf, va_df, y_val,
    method="LAC", alpha=alpha, seed=seed,
)
```

#### 6.5.3 Tiêu chí parity

- `|coverage_ours - coverage_mapie| ≤ 0.005`
- `|mean_set_size_ours - mean_set_size_mapie| ≤ 0.01`

Nếu lệch hơn, điều tra: MAPIE có thể dùng `cv="prefit"` và thứ tự lớp khác.
Ghi kết quả parity vào `p4_mapie_crosscheck.csv`, kể cả khi fail — đó là bằng
chứng implementation đúng.

### 6.6 Test

```python
def test_split_conformal_coverage_mc() -> None:
    """Monte Carlo: coverage trung bình trên 200 lần lặp nằm trong ±2pp."""
    ...

def test_mondrian_group_coverage_when_enough_data() -> None:
    ...

def test_mondrian_falls_back_when_group_too_small() -> None:
    ...

def test_selective_risk_decreases_with_lower_coverage() -> None:
    """Risk-coverage curve phải đơn điệu không tăng khi coverage giảm (trung bình)."""
    ...

def test_neg_set_size_confidence_matches_singleton_logic() -> None:
    ...
```

### 6.7 AC

- [ ] P4/P6 dùng `conf_df` cho quantile, `cal_df` cho calibrator.
- [ ] Mondrian có `min_group_size`, `status`, fallback được log.
- [ ] Có label-conditional coverage như diagnostic.
- [ ] Có bảng risk@fixed-coverage và so sánh 5 uncertainty rankings.
- [ ] Có singleton-based selective metrics.
- [ ] MAPIE parity pass hoặc fail được ghi rõ.
- [ ] Mọi bảng có CI qua seed.

---

## 7. Đợt 5 — P2 pitfall audit `[HIGH]`

Mục tiêu: biến P2 từ "chạy 5 pitfall" thành **thực nghiệm có đối chứng**, mỗi
pitfall cô lập đúng một cơ chế, có CI, và có ít nhất một kết quả âm tính được
báo cáo trung thực.

### 7.1 Vấn đề hiện tại

1. `no_dedup_leakage` dùng `df_orig` (chưa dedup, chưa CLEAN) và `StratifiedKFold`
   trên row → thay đổi **nhiều thứ cùng lúc**: row set, phân bố, và cơ chế split.
   Không thể quy inflation cho riêng "duplicate leakage".
2. `split_after_scaling` chỉ thử scaling — một pitfall rất yếu, gần như không gây
   inflation với StandardScaler. Cần thêm pitfall mạnh hơn (feature selection
   trước split, target encoding trước split) để bảng có ý nghĩa.
3. `smote_before_split` trên dataset 50/50 gần như **no-op**: chỉ thêm 24 rows.
   Đây là kết quả đáng báo cáo, nhưng phải báo là "near-zero effect", không được
   để bảng trông như SMOTE nguy hiểm.
4. Không có CI, không có overlap count, không có seed lặp.

### 7.2 Thiết kế factorial

Mỗi arm bắt đầu từ **cùng một `dev_df` CLEAN đã dedup** và **cùng một fold set**
(trừ arm liên quan đến thay đổi row set). Chỉ thay đổi một khía cạnh.

| Arm | Thay đổi duy nhất | Cơ chế kỳ vọng |
|---|---|---|
| `clean_reference` | không | baseline |
| `scale_before_split` | fit scaler trên toàn dev rồi CV | rò rỉ thống kê, inflation rất nhỏ |
| `feature_select_before_split` | chọn top-k feature bằng AUC trên toàn dev | selection bias, inflation vừa |
| `oversample_before_split` | random oversample minority trước CV | duplicate rows across folds |
| `smote_before_split` | SMOTE thật (imblearn) trước CV | tương tự, nhưng synthetic |
| `no_dedup` | dùng RAW chưa dedup, cùng protocol | duplicate leakage |
| `tune_on_test` | chọn model/threshold bằng test | optimistic selection |
| `calibrate_on_test` | fit Platt trên test | calibration giả |
| `impute_impossible_before_split` | thay BP ngoài ngưỡng bằng median tính trên **toàn bộ** data (gồm test) | test statistics leak vào train |

Ghi chú:

- `smote_before_split` phải dùng `imblearn.over_sampling.SMOTE` nếu có trong
  requirements; nếu không, dùng random oversampling và ghi rõ "SMOTE-like".
  Không được gọi random oversampling là SMOTE trong paper.
- `impute_impossible_before_split` là pitfall thật: median/mean tính trên toàn
  bộ data (kể cả test) rồi dùng để điền trong train → thông tin test rò rỉ vào
  quá trình fit. Đây là biến thể của "preprocessing before split" mà
  `split_after_scaling` không bắt được.
- `tune_on_test` mô phỏng: thử 20 cấu hình, chọn cấu hình tốt nhất trên test,
  báo AUC "tốt nhất" vs AUC trung bình. Đây là bằng chứng định lượng cho
  "test-set tuning inflates by X".

### 7.3 Cấu trúc code

```python
@dataclass(frozen=True)
class PitfallArm:
    name: str
    mechanism: str
    transform: Callable[[pd.DataFrame, np.ndarray], tuple[pd.DataFrame, np.ndarray]]
    split_mode: Literal["same_folds", "resplit"]
    expected_direction: Literal["up", "none", "down"]
```

```python
def run_p2_pitfalls(...) -> dict[str, Any]:
    ...
    folds = generate_grouped_cv_folds(dev_df, n_splits=n_folds, seed=seed)
    for arm in build_arms(cfg.pitfalls):
        X_arm, y_arm, folds_arm = arm.transform(dev_df, y_dev, folds)
        aucs, accs = [], []
        for tr_idx, va_idx in folds_arm:
            ...
        rows.append({...})
```

Mỗi arm lặp qua **5 seed** (không chỉ 1) để có CI. Chi phí: 9 arm × 5 seed × 5
fold × 1 model = 225 fits; với LightGBM ~2 s/fit → ~8 phút. Chấp nhận được.

### 7.4 Đo overlap

Với arm liên quan duplicate:

```python
def count_feature_hash_overlap(
    train_df: pd.DataFrame, val_df: pd.DataFrame
) -> int:
    tr = set(compute_feature_hashes(train_df).tolist())
    va = set(compute_feature_hashes(val_df).tolist())
    return len(tr & va)
```

Ghi `overlap_groups` và `overlap_rows` vào output. Đây là bằng chứng trực tiếp
cho cơ chế, không chỉ là suy luận.

### 7.5 Output schema

`results/p2_pitfalls/p2_pitfall_inflation.csv`:

| Cột | Ý nghĩa |
|---|---|
| `pitfall` | tên arm |
| `mechanism` | mô tả cơ chế |
| `seed` | seed |
| `fold` | fold |
| `auc`, `accuracy`, `brier`, `ece` | metric |
| `overlap_groups`, `overlap_rows` | mức rò rỉ |
| `n_train`, `n_val` | kích thước |

`p2_summary.csv`:

| Cột | Ý nghĩa |
|---|---|
| `pitfall` | |
| `auc_mean`, `auc_ci_low`, `auc_ci_high` | |
| `delta_auc_vs_clean` | |
| `delta_auc_ci_low`, `delta_auc_ci_high` | paired bootstrap |
| `delta_accuracy`, `delta_brier`, `delta_ece` | |
| `verdict` | `inflated` / `no_effect` / `deflated` |

`verdict` suy ra từ CI: nếu CI của delta chứa 0 → `no_effect`; nếu toàn dương →
`inflated`; toàn âm → `deflated`. Không được gán verdict bằng mắt.

### 7.6 Test

```python
def test_p2_clean_reference_has_zero_delta() -> None:
    ...

def test_p2_no_dedup_reports_positive_overlap() -> None:
    ...

def test_p2_smote_arm_is_near_noop_on_balanced_data() -> None:
    """Dataset 50/50 -> oversampling thêm <= 1% rows; delta AUC phải nhỏ."""
    ...
```

Test cuối là regression cho phát hiện đã biết: nếu ai đó đổi dataset hoặc
threshold làm SMOTE thành arm mạnh, test sẽ nhắc reviewer kiểm tra lại.

### 7.7 AC

- [ ] Mỗi arm chỉ thay đổi một cơ chế, có test.
- [ ] Có `overlap_groups`/`overlap_rows` cho arm duplicate.
- [ ] Có 5 seed, có CI cho delta.
- [ ] `verdict` được suy ra từ CI, không hardcode.
- [ ] Bảng paper có cột "near-zero effect" cho SMOTE, kèm giải thích 50/50.
- [ ] Không arm nào chạm final test.

---

## 8. Đợt 6 — C3 method & ablations `[HIGH]`

Mục tiêu: biến C3 từ "có thử" thành "có thể bảo vệ trước reviewer", kể cả khi
kết quả là âm tính.

### 8.1 Vấn đề hiện tại

`p5_c3_ablations.py`:

- Chỉ CLEAN, chỉ LightGBM, chỉ `engineered`.
- Không có **control arm** cho CL: nếu CL giảm loss vì regularization ngẫu nhiên,
  ta không phân biệt được với "noise-aware".
- Không có thí nghiệm **inject noise** để chứng minh CL hoạt động đúng chức năng.
- Không có phân tích **known conflicts**: dataset có 17 nhóm / 34 rows label xung
  đột — đây là ground truth nhỏ nhưng thật để đo precision/recall của CL.
- Kết luận "không có gain" chưa có **equivalence test**; p > 0.05 không chứng
  minh không khác biệt.

### 8.2 Thiết kế ablation

#### 8.2.1 Grid

| Arm | Monotonic | CL weights | Mục đích |
|---|---|---|---|
| `base` | không | không | baseline |
| `mono` | có | không | C3-A |
| `cl` | không | có | C3-B |
| `mono_cl` | có | có | tương tác |
| `random_weight` | không | random weights cùng phân bố tần suất | **control** cho CL |
| `mono_random_weight` | có | random weights | control tương tác |

`random_weight` được sinh bằng cách giữ nguyên **số rows bị downweight** và
**phân bố trọng số** như CL, nhưng gán ngẫu nhiên cho rows:

```python
def random_weights_like(weights: np.ndarray, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(weights)
```

Nếu `cl` tốt hơn `random_weight`, đó là bằng chứng CL chọn đúng rows. Nếu
`cl ≈ random_weight`, kết luận trung thực: "gain comes from reweighting
regularization, not from noise identification".

#### 8.2.2 Dùng cùng hyperparameter

Tất cả arm phải dùng **cùng bộ params** đã tune cho LightGBM ở P1 (không dùng
default). Nếu không, chênh lệch có thể do model capacity, không do C3.

```python
base_params = load_tuned_params("CLEAN", "engineered", "lightgbm")
for arm in arms:
    pipe = build_model_pipeline("lightgbm", "engineered", seed=seed,
                                clf_params=base_params)
```

`load_tuned_params` là helper mới đọc `results/p1_baselines/p1_tuned_params.json`.
Nếu file thiếu hoặc không có entry, **raise** — không silently dùng default, vì
khi đó ablation so sánh nhầm cấu hình.

Với `mono`, truyền thêm `monotone_constraints` nhưng giữ nguyên các params khác.

#### 8.2.3 Feature set

Chạy cả `engineered` và `engineered_extended`. Nếu C3-A chỉ có lợi trên
`engineered_extended` (nơi có `is_hypotensive`), đó là phát hiện đáng báo.

### 8.3 Thí nghiệm inject noise (quan trọng nhất)

#### 8.3.1 Thiết kế

Trên **training fold**, lật nhãn ngẫu nhiên với tỉ lệ `η ∈ {0.05, 0.10, 0.20}`,
giữ nguyên validation fold sạch. So sánh:

- `base` train trên nhãn nhiễu
- `cl` train trên nhãn nhiễu với weights ước lượng từ chính nhãn nhiễu
- `oracle` train trên nhãn gốc (upper bound, chỉ để tham chiếu)

Kỳ vọng: khi `η` tăng, khoảng cách `base` – `oracle` tăng; `cl` thu hẹp khoảng
cách. Nếu `cl` không thu hẹp, đó là negative result rõ ràng và đáng công bố.

#### 8.3.2 Code

```python
def inject_label_noise(
    y: NDArray[np.int64], *, rate: float, seed: int
) -> NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    flip = rng.random(y.size) < rate
    out = y.copy()
    out[flip] = 1 - out[flip]
    return out
```

Lưu ý: chỉ flip trong train fold; không bao giờ flip validation. Ghi rõ số rows
bị flip thực tế.

#### 8.3.3 Output

`p5_noise_injection.csv`:

| noise_rate | arm | auc_mean | auc_ci | delta_vs_base | delta_vs_oracle |

Vẽ hình: x = noise rate, y = AUC, 3 đường (base, cl, oracle).

### 8.4 Known-conflict recovery

#### 8.4.1 Dữ liệu

17 nhóm feature trùng với label xung đột (34 rows). Đây là "ground truth" cho
label noise ở mức feature-identical.

#### 8.4.2 Đo

```python
conflict_mask = rows thuộc nhóm có y.nunique() > 1
flagged = cl_weights < 1.0
precision = (flagged & conflict_mask).sum() / flagged.sum()
recall = (flagged & conflict_mask).sum() / conflict_mask.sum()
```

Với 34 rows, recall rất nhiễu; báo kèm CI bootstrap và **không** kết luận mạnh.
Đây là phân tích mô tả, không phải bằng chứng chính.

### 8.5 Equivalence test cho "no gain"

Nếu muốn nói "C3 không cải thiện", cần TOST (two one-sided tests) với margin
`δ = 0.005` AUC:

```python
def tost_equivalence(
    diffs: NDArray[np.float64],
    *,
    margin: float,
    n_folds: int = 5,
) -> dict[str, float]:
    """TOST on paired differences with Nadeau-Bengio corrected SE."""
    ...
    p_lower = stats.t.sf((mean + margin) / se, df)
    p_upper = stats.t.cdf((mean - margin) / se, df)
    return {"p_tost": max(p_lower, p_upper), "equivalent": max(p_lower, p_upper) < 0.05}
```

Báo cả NB test (khác biệt) và TOST (tương đương). Chỉ được viết "no meaningful
difference" khi TOST pass; nếu không, viết "inconclusive".

### 8.6 Test

```python
def test_inject_noise_rate_is_accurate() -> None:
    ...

def test_random_weights_preserve_multiset() -> None:
    ...

def test_p5_all_arms_share_same_params() -> None:
    ...

def test_p5_never_injects_noise_into_validation() -> None:
    ...
```

### 8.7 AC

- [ ] 6 arm × 2 feature set × 5 seed chạy được.
- [ ] `random_weight` control có mặt và được báo cáo.
- [ ] Noise injection ở 3 mức, có hình.
- [ ] Known-conflict precision/recall được báo kèm cảnh báo n=34.
- [ ] Có TOST; kết luận dùng đúng từ ("equivalent" / "inconclusive").
- [ ] Nếu không gain, paper ghi negative result, không ẩn.

---

## 9. Đợt 7 — Explainability `[MEDIUM]`

Mục tiêu: SHAP không chỉ là hình đẹp, mà là bằng chứng có thể kiểm tra và có
cảnh báo đúng.

### 9.1 Vấn đề hiện tại

- P7 chỉ giải thích **monotonic LightGBM**, không phải model được chọn cuối.
- Chỉ lấy fold 0 của mỗi seed, không phải model refit trên toàn dev.
- Chỉ có global bar chart; thiếu beeswarm, dependence, local waterfall.
- Không nhóm feature theo miền lâm sàng → `ap_hi`, `ap_lo`, `map_bp`,
  `pulse_pressure` chia nhau importance và làm loãng thông điệp.
- Không so sánh với permutation importance.

### 9.2 Giải thích model nào?

Tách hai mục đích:

1. **Primary explanation**: model tốt nhất được chọn ở P8 (có thể là ensemble).
   Nếu ensemble, dùng SHAP cho một member đại diện (LightGBM) và ghi rõ.
2. **C3-A explanation**: monotonic GBDT, để kiểm tra constraint có được tôn
   trọng. Đây là hình phụ.

Refit trên **dev-train** (ví dụ 80% dev), giải thích trên **dev-explanation**
(20% dev còn lại, không dùng để fit). Không giải thích in-sample: SHAP trên chính
rows đã fit sẽ phóng đại importance và che overfit.

Nếu muốn giải thích trên test, chỉ làm **một lần** trong P8, sau khi test đã được
dùng cho metric; khi đó ghi rõ "SHAP computed on the locked test set as part of
the one-shot final evaluation". Không được dùng test để chọn feature hay viết
kết luận rồi quay lại chỉnh model.

### 9.3 Feature groups

```python
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "blood_pressure": ("ap_hi", "ap_lo", "map_bp", "pulse_pressure", "bp_ratio", "bp_stage", "is_hypotensive"),
    "anthropometric": ("age_years", "height", "weight", "bmi", "age_bmi"),
    "metabolic": ("cholesterol", "gluc", "metabolic_load", "risk_factor_count"),
    "behavioral": ("smoke", "alco", "active"),
    "demographic": ("gender",),
}
```

Báo cáo **grouped importance** = tổng mean|SHAP| trong nhóm. Đây là con số nên
đưa vào abstract, không phải rank của từng biến collinear.

### 9.4 Hình và bảng

| Output | Mô tả |
|---|---|
| `p7_shap_beeswarm.png/pdf` | beeswarm top-15 |
| `p7_shap_dependence_<feat>.png` | dependence cho 4 feature quan trọng nhất trong 4 nhóm khác nhau |
| `p7_shap_waterfall_<case>.png` | 3 bệnh nhân: risk thấp / trung bình / cao (theo percentile 10/50/90) |
| `p7_grouped_importance.csv` | importance theo nhóm |
| `p7_permutation_importance.csv` | permutation importance trên explanation set, 30 lần lặp |
| `p7_rank_stability.csv` | Kendall tau, Jaccard top-10, qua seed |

### 9.5 Stability

`compute_rank_stability` hiện có; bổ sung:

```python
def jaccard_top_k(rankings: list[list[str]], k: int = 10) -> float:
    sets = [set(r[:k]) for r in rankings]
    scores = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            scores.append(len(sets[i] & sets[j]) / len(sets[i] | sets[j]))
    return float(np.mean(scores))
```

Báo cả Kendall tau trung bình và Jaccard top-10. Nếu top-10 không ổn định, đó là
cảnh báo cho paper: "feature importance should not be over-interpreted".

### 9.6 Clinical sanity check

`clinical_direction_sanity_check` đã có; mở rộng:

- So sánh dấu Spearman với kỳ vọng lâm sàng cho **từng feature**, không chỉ
  increasing/decreasing list.
- Với monotonic model, kiểm tra thêm: tăng feature theo grid, score không đổi
  hướng (test hành vi, xem 5.5).
- Ghi rõ feature nào `unexpected`, kèm giải thích khả dĩ (confounding, collider,
  measurement artifact). Không được bỏ qua.

### 9.7 Cảnh báo bắt buộc trong paper

- "SHAP values are associational, not causal."
- "Correlated BP features share credit; grouped importance is more robust."
- "Explanations computed on a dev subset, not the locked test set."
- "Self-reported features and proxy labels limit clinical interpretation."

### 9.8 AC

- [ ] SHAP cho model được chọn, không hardcode monotonic.
- [ ] Có beeswarm, 4 dependence plots, 3 waterfall cases.
- [ ] Có grouped importance và permutation importance.
- [ ] Có Jaccard top-10 + Kendall tau.
- [ ] Có cảnh báo associational/causal trong caption.

---

## 10. Đợt 8 — Paper assets `[HIGH]`

Mục tiêu: `make all` tạo ra mọi bảng/hình trong paper, có manifest và kiểm tra
tính tái lập.

### 10.1 Cấu trúc output

```
results/
  manifest.json                 # git hash, config hash, seeds, versions, timestamp
  p0_audit/
  p1_baselines/
  ...
  p8_paper_tables/
    table1_cohort.csv
    table2_main_results.csv
    table3_calibration.csv
    table4_conformal.csv
    table5_subgroups.csv
    table6_ablation.csv
    table7_pitfalls.csv
paper/
  tables/*.tex
  figures/*.pdf
```

`paper/` là thư mục mới; `results/` vẫn là nguồn số duy nhất. Không copy số tay
vào LaTeX.

### 10.2 Bảng chính

| Bảng | Nội dung | Nguồn |
|---|---|---|
| T1 | Cohort characteristics RAW vs CLEAN, kèm removed vs retained | P0 |
| T2 | Main results: model × variant × feature set, AUC/ACC/F1/Sens/Spec/Brier/ECE/MCE + CI | P1 |
| T3 | Calibration: method × metric, slope/intercept, subgroup ECE | P3 |
| T4 | Conformal: coverage/set size/singleton, marginal + Mondrian + label-conditional | P4 |
| T5 | Subgroup: EO gap, calibration gap, coverage gap, set size | P6 |
| T6 | C3 ablation + control + noise injection + TOST | P5 |
| T7 | Pitfall inflation với CI và verdict | P2 |

Mỗi bảng có cột `n_seeds`, `n_folds`, `ci_method`. Caption tự sinh từ metadata,
không viết tay.

### 10.3 Figure standards

- 300 dpi, font ≥ 8pt, kích thước cột đơn 3.5 in / cột đôi 7.0 in.
- PDF vector cho hình chính; PNG 300 dpi cho supplementary.
- Màu an toàn cho người mù màu (Okabe–Ito palette).
- Mọi hình có error bar/CI nếu có thể.
- Không dùng 3D, không dùng pie chart.

### 10.4 Manifest

```python
def build_run_manifest(cfg, *, phases: Sequence[str]) -> dict[str, Any]:
    return {
        "git_commit": get_git_hash(),
        "git_dirty": bool(git_status_porcelain()),
        "config_sha256": compute_config_hash(cfg.to_hashable_dict()),
        "seeds": list(cfg.base.splits.seeds),
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in REQUIRED_PKGS},
        "phases": list(phases),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": sha256_file(cfg.base.data.candidate_paths[0]),
    }
```

Ghi vào `results/manifest.json` ở **cuối** `make all`. Nếu `git_dirty=True`,
in cảnh báo đỏ; paper không được trích kết quả từ run dirty.

### 10.5 `make` targets

```makefile
.PHONY: reproduce paper verify

reproduce: lint typecheck test p0 p1 p2 p3 p4 p5 p6 p7 p8 manifest
	@echo "Full reproduction complete."

manifest:
	$(PYTHON) -m src.cli manifest

paper: p8
	$(PYTHON) -m src.cli paper-assets

verify:
	$(PYTHON) -m src.cli verify-results --tolerance 1e-6
```

`verify-results`: so sánh `results/**/*.csv` với hash trong
`results/manifest.json`; nếu khác quá tolerance, fail. Đây là cách chứng minh
"reproducible" thay vì chỉ tuyên bố.

### 10.6 Model card & data card

Đã có renderer; bổ sung:

- **Data card**: variant definitions, threshold table, removed-row target rate,
  known conflicts, license, "not for clinical use".
- **Model card**: intended use, training data, hyperparameters, metrics with CI,
  subgroup performance, calibration, conformal coverage, limitations, ethical
  considerations.
- **Không** ghi "diagnostic tool"; ghi "risk stratification research prototype".

### 10.7 Limitations (bắt buộc)

1. Self-reported features, không có ground-truth lâm sàng.
2. Target `cardio` là biến nhị phân tổng hợp, không phải endpoint được adjudicate.
3. Dataset cân bằng 50/50 khác prevalence thực tế → calibration và DCA phải
   hiệu chỉnh lại trước khi dùng lâm sàng.
4. CLEAN loại disproportionately high-risk rows → estimate có thể lệch.
5. Không có external validation.
6. SHAP là associational.
7. Không dùng cho quyết định điều trị.

### 10.8 AC

- [ ] `make reproduce` chạy từ repo sạch, không lỗi.
- [ ] `results/manifest.json` có git hash, config hash, dataset hash.
- [ ] `make verify` pass trên run thứ hai.
- [ ] 7 bảng LaTeX sinh tự động, không số viết tay.
- [ ] Hình 300 dpi, PDF vector cho hình chính.
- [ ] Data card + model card cập nhật.
- [ ] Limitations có đủ 7 mục.

---

## 11. Hạ tầng: config, CLI, test

### 11.1 Config schema — tổng hợp thay đổi

`src/core/config_schema.py` cần thêm:

```python
class SplitConfig(BaseModel):
    test_size: float
    n_folds: int
    seeds: list[int]
    cal_fraction_within_train: float
    conf_fraction_within_train: float      # MỚI
    manifest_path: str

class PreprocessingConfig(BaseModel):       # MỚI
    scaler: Literal["standard", "robust", "none"] = "standard"
    scaler_sensitivity: list[str] = ["standard", "robust"]

class TuningConfig(BaseModel):
    n_trials: int
    inner_folds: int
    inner_seeds: list[int]
    metric: str
    direction: Literal["minimize", "maximize"]
    tune_fraction: float = 0.20             # MỚI
    nested_sensitivity_models: list[str] = []   # MỚI

class EnsembleConfig(BaseModel):            # MỚI
    enabled: bool
    members: list[str]
    weights: list[float] | None = None
```

Validator quan trọng:

```python
@model_validator(mode="after")
def _check_split_fractions(self) -> "SplitConfig":
    if self.cal_fraction_within_train + self.conf_fraction_within_train >= 1.0:
        raise ValueError("cal + conf fractions must sum to < 1")
    return self
```

Mọi field mới phải vào `to_hashable_dict()` để config hash thay đổi.

### 11.2 CLI

`src/cli.py` thêm flag:

```
p1  --tune / --no-tune  --nested-sensitivity  --scaler {standard,robust}
p4  --seeds 42,101  --max-folds 2
p6  --seeds ...      --max-folds ...
p8  --confirm-holdout  --candidates lgbm,catboost  --variants RAW,CLEAN
all --skip-heavy
```

Nguyên tắc: mọi tham số ảnh hưởng kết quả phải đi qua CLI **và** được log vào
provenance. Không có biến môi trường ẩn.

### 11.3 Test pyramid

| Tầng | Nội dung | Thời gian |
|---|---|---|
| Unit | công thức metric, split hash-disjoint, feature engineering | < 10 s |
| Integration | pipeline nhỏ trên synthetic 5k rows, 2 fold | < 2 min |
| Statistical | coverage Monte Carlo, DeLong vs slow implementation | < 5 min |
| Regression | snapshot P0 counts, feature list, config hash | < 30 s |
| Smoke | `python -m src.cli p0 --dry-run` | < 1 min |

Đánh dấu `@pytest.mark.slow` cho test > 30 s; `make test` chạy tất cả trừ slow,
`make test-full` chạy hết.

### 11.4 Determinism

- Đặt `OMP_NUM_THREADS=1`, `PYTHONHASHSEED=42` trong Makefile (đã có hashseed).
- Với verification, chạy single-thread để tránh BLAS nondeterminism.
- Ghi `n_jobs` vào manifest; nếu `n_jobs > 1`, chấp nhận sai số nhỏ và ghi rõ.

### 11.5 CI (GitHub Actions)

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync --frozen --all-groups
      - run: make lint
      - run: make typecheck
      - run: make test
```

Không chạy P1–P8 trong CI (quá nặng). Chỉ chạy smoke P0 trên 2,000 rows sample.

---

## 12. Thứ tự PR và ước lượng công việc

| PR | Nội dung | Phụ thuộc | Ước lượng |
|---|---|---|---|
| #1 | `split_fit_cal_conf_grouped` + V1 cho P4/P6 | — | 0.5 ngày |
| #2 | `split_tuning_eval_grouped` + V2 cho P1 | — | 0.5 ngày |
| #3 | Repeated seeds P3/P4/P6 + CI | #1 | 1 ngày |
| #4 | Metrics: MCE, slope/intercept, DCA, DeLong, McNemar | — | 1.5 ngày |
| #5 | Features: hypotension, extended, scaler | — | 1 ngày |
| #6 | Variants: quantile, AHA, target_balance_delta | #5 | 1 ngày |
| #7 | Models: search space, ensemble, monotonic | #5 | 1.5 ngày |
| #8 | Conformal: Mondrian fallback, label-conditional, selective | #1, #3 | 1.5 ngày |
| #9 | P2 factorial + overlap + verdict | #4 | 1 ngày |
| #10 | P5 control arm + noise injection + TOST | #4, #7 | 1.5 ngày |
| #11 | P7 SHAP mở rộng | #5, #7 | 1 ngày |
| #12 | P8 paper assets + manifest + verify | tất cả | 2 ngày |
| #13 | Data card/model card/limitations/README | #12 | 1 ngày |

Tổng: ~15 ngày làm việc, chưa tính thời gian chạy máy.

### 12.1 Compute budget

| Phase | Fits (ước tính) | Thời gian CPU |
|---|---|---|
| P1 main (2 variant × 2 feature set × (7 model + 3 base của ensemble) × 25 fold) | ~1,000 | 5–7 h |
| P1 tuning (2 × 2 × 7 × 20 × 5) | 2,800 | 3–5 h |
| P2 (9 arm × 5 seed × 5 fold) | 225 | 20–30 min |
| P3 (2 variant × 5 seed × 5 fold) | 50 | 10 min |
| P4/P6 (2 variant × 5 seed × 5 fold) | 50 mỗi phase | 20 min mỗi phase |
| P5 (6 arm × 2 fs × 25 + noise 3×3×25) | 525 | 1–2 h |
| P7 (5 seed × SHAP 2k rows) | 5 | 20 min |
| **Tổng** | ~4,500 | **10–15 h CPU** |

Trên Kaggle free tier (4 vCPU), chia thành 2–3 session. Ghi rõ trong paper:
"all experiments run on CPU, no GPU".

### 12.2 Nếu budget không đủ

Thứ tự cắt (từ ít ảnh hưởng nhất):

1. `soft_vote_5` → chỉ giữ `soft_vote_3`.
2. P5 noise injection 20% → chỉ 5%/10%.
3. P7 waterfall → chỉ beeswarm + dependence.
4. P2 arm `feature_select_before_split` → bỏ, giữ 6 arm.
5. Seeds 5 → 3 cho P4/P6 (ghi rõ là deviation).

**Không được cắt**: V1, V2, V3, DeLong/McNemar, manifest, limitations.

---

## 13. Risk register

| Risk | Xác suất | Ảnh hưởng | Giảm thiểu |
|---|---|---|---|
| Runtime vượt free tier | Cao | Trung bình | Cắt theo 12.2, lưu checkpoint từng phase |
| MAPIE API thay đổi | Trung bình | Thấp | Pin version; cross-check là optional, không chặn |
| CatBoost/XGB monotonic API khác | Trung bình | Trung bình | Test riêng từng backend; fallback LightGBM |
| Nhóm nhỏ → Mondrian toàn set 2 | Cao | Trung bình | `min_group_size`, báo fallback, sensitivity |
| Config hash đổi → P0 cũ không khớp | Chắc chắn | Thấp | Re-run P0, ghi changelog |
| Kết quả không ổn định giữa seed | Trung bình | Cao | 5 seed, CI, không chọn seed đẹp |
| Ensemble không hơn single | Trung bình | Thấp | Báo negative result |
| CL không có gain | Trung bình | Trung bình | Control arm + TOST, báo trung thực |
| Reviewer đòi external validation | Cao | Cao | Ghi limitation rõ; không tuyên bố quá mức |
| Số liệu guide không khớp code | Chắc chắn | Trung bình | Luôn tính lại từ code, không copy guide |

---

## 14. Gate report template

Sau mỗi đợt, báo cáo đúng 4 mục:

```markdown
## Gate <N> — <tên đợt>

### 1. Đã chạy
- Lệnh:
- Commit:
- Thời gian:
- Số fits:

### 2. Bảng chính
<bảng tóm tắt, kèm CI>

### 3. Bất thường / caveat
- <số liệu bất ngờ, lý do khả dĩ>
- <test nào fail, đã xử lý thế nào>

### 4. Quyết định cần con người
- [ ] <câu hỏi cụ thể, có phương án A/B>
```

Không được chuyển đợt nếu mục 4 chưa được trả lời.

---

## 15. Checklist tổng

### 15.1 Trước khi chạy P1

- [ ] V1: `conf_df` tách khỏi `cal_df`, có test hash-disjoint.
- [ ] V2: `tune_df` tách khỏi `eval_df`, có test.
- [ ] V3: P3/P4/P6 nhận `seeds`, có cột `seed`.
- [ ] Config schema updated, config hash mới.
- [ ] P0 re-run trên commit mới, artifact khớp.
- [ ] `make lint typecheck test` pass.

### 15.2 Trước khi chạy P4/P6

- [ ] Metrics mới (MCE, slope, DeLong) có test.
- [ ] Mondrian `min_group_size` + `status` hoạt động.
- [ ] Selective có fixed-coverage table.
- [ ] MAPIE nhận `conf_df`.

### 15.3 Trước khi chạy P8

- [ ] P1–P7 hoàn tất, không còn TODO trong bảng chính.
- [ ] Ensemble có hoặc có lý do không làm.
- [ ] P5 có control arm + TOST.
- [ ] P2 có verdict từ CI.
- [ ] `results/manifest.json` sinh đúng.

### 15.4 Trước khi submit

- [ ] `make reproduce` từ repo sạch.
- [ ] `make verify` pass.
- [ ] Không số nào viết tay trong LaTeX.
- [ ] Related-work table vẫn là TODO do người điền.
- [ ] Limitations đủ 7 mục.
- [ ] Data card + model card khớp code.
- [ ] Không tuyên bố "clinical use".
- [ ] Git tag `v1.0-paper` + Zenodo DOI (nếu journal yêu cầu).

---

## 16. Những điều tuyệt đối không làm

1. **Không** dùng test set để chọn model, threshold, calibrator, hay `q_hat`.
2. **Không** fit scaler/imputer/encoder ngoài Pipeline.
3. **Không** báo metric mà không có CI khi đã có ≥ 3 seed.
4. **Không** gọi random oversampling là SMOTE.
5. **Không** trích số từ `RESEARCH_UPGRADE_GUIDE.md` mà không chạy lại.
6. **Không** bỏ qua nhóm có coverage thấp; phải báo.
7. **Không** tuyên bố "no difference" nếu chưa làm TOST.
8. **Không** commit dữ liệu thô.
9. **Không** commit kết quả từ run `git_dirty=True` vào paper.
10. **Không** thêm C3 idea thứ ba khi hai idea hiện tại chưa được ablation đầy đủ.

---

## 17. Liên hệ với tài liệu khác

- `docs/RESEARCH_UPGRADE_GUIDE.md`: đề xuất nâng cấp ở mức ý tưởng; tài liệu này
  là bản triển khai. Khi hai tài liệu xung đột, **tài liệu này thắng** vì đã
  kiểm chứng với code.
- `docs/ARCHITECTURE.md`: cập nhật sau khi thêm module mới (`ensemble.py`,
  `metrics` mở rộng, `manifest.py`).
- `docs/DATA_CARD.md`: cập nhật sau Đợt 1.
- `docs/MODEL_CARD.md`: cập nhật sau Đợt 8.
- `docs/PROTOCOL_CHANGELOG.md`: tạo mới, ghi mọi thay đổi protocol.
- `results/related_work_TEMPLATE.csv`: giữ nguyên TODO, con người điền.

---

*Hết tài liệu. Cập nhật lần cuối: 2026-11-29.*

