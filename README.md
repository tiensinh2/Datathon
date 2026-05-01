# DATATHON 2026 — Vòng 1: Dự báo Revenue & COGS

> **Best submission:** `outputs/batch3_submit/ensemble_batch2_batch3_50_50.csv`
> **Leaderboard MAE:** **782.411** 
Ensemble 50/50 giữa hai mô hình LightGBM feature-diverse:
- `batch2` — baseline + `blend_50_50` COGS ratio
- `batch3` — baseline + 9 feature enrichment (year_trend, recent seasonal, web/inventory monthly)

---

## 1. Cấu trúc thư mục 

```
Datathon/
├── README.md                                 # File này
├── data/
│   └── raw/                                  # Dữ liệu thô (input)
│       ├── sales.csv                         # Bảng chính (Date, Revenue, COGS)
│       ├── sample_submission.csv             # Định nghĩa các ngày cần dự báo
│       ├── promotions.csv                    # Lịch khuyến mãi (cho promo features)
│       ├── web_traffic.csv                   # Dùng cho enrichment batch3
│       └── inventory.csv                     # Dùng cho enrichment batch3
│
├── src/
│   ├── batch2_best_variants.py               # Mô hình batch2 (blend_50_50)
│   ├── batch3_enriched.py                    # Mô hình batch3 (enrichment, kế thừa batch2)
│   ├── analyze_test_period.py                # Phân tích structural shift
│   └── analyze_enrichment.py                 # Phân tích bảng phụ trợ
│
├── outputs/
│   ├── audit_cogs_ratio/
│   │   └── submission_batch2_ratio_blend_50_50.csv    # batch2 final (LB 800.200)
│   ├── batch3_submit/
│   │   ├── submission_batch3_enriched_baseline.csv     # batch3 final (LB 825.860)
│   │   └── ensemble_batch2_batch3_50_50.csv            # ENSEMBLE FINAL (LB 782.411)
│   └── leaderboard_scores.csv                          # Tham chiếu các LB score
│
└── docs/
```

> Các file/folder khác (`src/baseline_recursive_*.py`, `src/batch10_*.py`, `outputs/blends_scores_only/`...) là kết quả thử nghiệm phụ và **không cần thiết** cho submission tốt nhất.

---

## 2. Yêu cầu hệ thống

- **Python**: 3.10+
- **OS**: Windows / Linux / macOS (đã test trên Windows + PowerShell)
- **RAM**: ≥ 8GB (đủ cho training)
- **Thời gian chạy đầu-cuối**: ~30-40 phút

### Cài đặt thư viện

```bash
pip install numpy pandas scikit-learn lightgbm
```

Phiên bản đã test:
```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
lightgbm>=4.0
```

---

## 3. Hướng dẫn tái lập kết quả

### Bước 1 — Sinh submission `batch2` (baseline + blend_50_50 COGS)

```bash
python src/batch2_best_variants.py `
    --variants ratio_blend_50_50 `
    --out-dir outputs/audit_cogs_ratio
```

**Thời gian**: ~12-15 phút. **Output**:
- `outputs/audit_cogs_ratio/submission_batch2_ratio_blend_50_50.csv`
- `outputs/audit_cogs_ratio/batch2_summary.csv` (CV scores)

**CV mong đợi (2-fold rolling)**:
- F1 (2021-07 → 2022-12): Composite ≈ 615k
- F2 (2020-01 → 2021-07): Composite ≈ 591k
- Median ≈ 603k

### Bước 2 — Sinh submission `batch3` (enrichment)

```bash
python src/batch3_enriched.py `
    --cv-mode rolling4 `
    --rolling-horizon 548 --rolling-stride 365 --n-folds 2 `
    --variants enriched_baseline `
    --out-dir outputs/batch3_submit
```

**Thời gian**: ~13-15 phút. **Output**:
- `outputs/batch3_submit/submission_batch3_enriched_baseline.csv`
- `outputs/batch3_submit/batch3_summary.csv`

**CV mong đợi (2 fold gần)**:
- R01 (2021-07 → 2022-12): Composite ≈ 548k
- R02 (2020-07 → 2021-12): Composite ≈ 589k
- Mean ≈ 569k

### Bước 4 — Tạo ensemble 50/50 (submission tốt nhất)

```bash
python -c "import pandas as pd; b2 = pd.read_csv('outputs/audit_cogs_ratio/submission_batch2_ratio_blend_50_50.csv'); b3 = pd.read_csv('outputs/batch3_submit/submission_batch3_enriched_baseline.csv'); ens = b2.copy(); ens['Revenue'] = 0.5 * b2['Revenue'] + 0.5 * b3['Revenue']; ens['COGS'] = 0.5 * b2['COGS'] + 0.5 * b3['COGS']; ens.to_csv('outputs/batch3_submit/ensemble_batch2_batch3_50_50.csv', index=False); print(f'Saved ensemble: Rev mean = {ens.Revenue.mean():,.0f}, COGS mean = {ens.COGS.mean():,.0f}')"
```

Hoặc dùng script Python rõ ràng hơn:

```python
# build_ensemble.py
import pandas as pd

b2 = pd.read_csv('outputs/audit_cogs_ratio/submission_batch2_ratio_blend_50_50.csv')
b3 = pd.read_csv('outputs/batch3_submit/submission_batch3_enriched_baseline.csv')

ens = b2.copy()
ens['Revenue'] = 0.5 * b2['Revenue'] + 0.5 * b3['Revenue']
ens['COGS']    = 0.5 * b2['COGS']    + 0.5 * b3['COGS']
ens.to_csv('outputs/batch3_submit/ensemble_batch2_batch3_50_50.csv', index=False)

print(f"Ensemble saved: Rev mean = {ens.Revenue.mean():,.0f}")
print(f"Expected LB MAE: ~782,411")
```

### Bước 5 — Submit lên Kaggle

File submit: **`outputs/batch3_submit/ensemble_batch2_batch3_50_50.csv`**

Định dạng (548 dòng, không header sai, không NaN):
```
Date,Revenue,COGS
2023-01-01,...,...
2023-01-02,...,...
...
2024-07-01,...,...
```

---

## 4. Các tham số quan trọng

### Trong `batch2_best_variants.py`
| Tham số | Giá trị | Mô tả |
|---|---|---|
| `--variants ratio_blend_50_50` | (cố định) | Variant tốt nhất (COGS blend) |
| `--cv-mode rolling6` (mặc định) | rolling 2-fold | Validation strategy |
| LightGBM `num_leaves` | 31 | (mặc định) |
| LightGBM `learning_rate` | 0,05 | (mặc định) |
| LightGBM `n_estimators` | 300 | (mặc định) |
| `RANDOM_STATE` | 42 | (cố định để reproducibility) |
| `BURN_IN_DAYS` | 364 | Bỏ những ngày đầu để các lag dài có giá trị |

### Trong `batch3_enriched.py`
| Tham số | Giá trị | Mô tả |
|---|---|---|
| `--variants enriched_baseline` | (cố định) | batch2 + 9 feature mới |
| `--rolling-horizon` | 548 | Đúng độ dài test period |
| `--rolling-stride` | 365 | Stride 1 năm cho 4 folds |
| `--n-folds` | 2 | Chỉ 2 fold gần (R01, R02) đáng tin |
| `--recent-years` | 4 | Cửa sổ cho `recent_avg_*` features |

---

## 5. 9 Feature mới trong batch3 (enrichment)

| Feature | Loại | Mô tả |
|---|---|---|
| `year_trend` | Trend | Số năm kể từ năm bắt đầu training |
| `year_frac` | Trend | Thời gian chia 365,25 ngày |
| `recent_avg_revenue_by_month` | Recent seasonal | Trung bình Revenue theo tháng (chỉ 4 năm gần) |
| `recent_avg_revenue_by_dayofweek` | Recent seasonal | Trung bình Revenue theo thứ trong tuần (4 năm gần) |
| `wt_sessions_monthly` | Static seasonal | Trung bình sessions theo tháng từ web_traffic |
| `wt_visitors_monthly` | Static seasonal | Trung bình unique_visitors theo tháng |
| `inv_avg_stock` | Static seasonal | Trung bình stock_on_hand theo tháng |
| `inv_avg_fill_rate` | Static seasonal | Trung bình fill_rate theo tháng |
| `inv_avg_stockout_rate` | Static seasonal | Trung bình stockout_flag theo tháng |

> Lưu ý: Các feature từ web_traffic/inventory là **mẫu hình mùa vụ tĩnh** (static monthly averages) — có thể dùng cho cả train và test dù dữ liệu phụ trợ kết thúc tại 2022-12-31.

---

## 6. Lộ trình cải tiến (LB scores)

| Bước | Mô tả | LB MAE | Δ |
|---|---|---|---|
| 0 | Baseline single-table (LGBM + single COGS ratio) | 810.000 | — |
| 1 | + COGS `blend_50_50` (mùa vụ theo tháng) | 800.200 | −9.800 |
| 2 | + Ensemble batch2 + batch3 enriched (50/50) | **782.411** | **−17.789** |
| | **Tổng** | | **−27.589** |

---
