# 🏠 House Price Prediction with CatBoost

A machine learning project that predicts house prices using **CatBoost Gradient Boosting** — zero internet required.

---

## 📌 Project Overview

| Item | Detail |
|------|--------|
| **Dataset** | Synthetic (2,000 houses, 8 features + 3 engineered) |
| **Target** | `SalePrice` (USD) |
| **Algorithm** | CatBoostRegressor |
| **Result** | R² ≈ 0.98, MAPE ≈ 3.7% |

---

## 🗂️ Project Structure

```
house-price-catboost/
├── house_price_prediction.py   ← main script (run this)
├── requirements.txt
├── catboost_house_model.cbm    ← saved model (after training)
├── 01_target_distribution.png
├── 02_price_by_neighborhood.png
├── 03_actual_vs_predicted.png
├── 04_residuals.png
└── 05_feature_importance.png
```

---

## ⚙️ How to Run

```bash
pip install -r requirements.txt
python house_price_prediction.py
```

No dataset download needed — data is generated in the script.

---

## 🛠️ Methodology

### Features used

| Feature | Type |
|---------|------|
| Neighborhood | Categorical (5 values) |
| Condition | Categorical (4 values) |
| SqFt, HouseAge, Bedrooms, Bathrooms | Numeric |
| Garage, Pool | Binary |

### Engineered features
| Feature | Description |
|---------|-------------|
| `RoomsPerSqFt` | SqFt / (Bedrooms + Bathrooms + 1) |
| `TotalRooms` | Bedrooms + Bathrooms |
| `IsNew` | 1 if HouseAge < 10 |

### Model
- Target: `log(SalePrice)` → back-transformed with `expm1`
- CatBoost handles categorical features natively (no one-hot encoding)
- Early stopping on validation set prevents overfitting

---

## 📊 Results

| Metric | Score |
|--------|-------|
| R² | ~0.98 |
| RMSE | ~$21,000 |
| MAE | ~$17,000 |
| MAPE | ~3.7% |

---

## 💡 Key Learnings
- CatBoost handles **categorical columns natively** — no manual encoding
- Predicting **log(price)** improves RMSE significantly
- **Early stopping** prevents overfitting automatically

---

## 🔧 Stack
Python · CatBoost · scikit-learn · pandas · NumPy · matplotlib
