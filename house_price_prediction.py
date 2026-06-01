# ============================================================
#  House Price Prediction with CatBoost
#  Dataset : Synthetic (no internet required)
#  Author  : <Your Name>
# ============================================================

# pip install catboost scikit-learn pandas numpy matplotlib seaborn

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from catboost import CatBoostRegressor, Pool

# ── 1. Generate Dataset ───────────────────────────────────────────────────────
print("📦 Generating house price dataset …")
np.random.seed(42)
n = 2000

neighborhoods = np.random.choice(
    ['Downtown', 'Suburb', 'Rural', 'Uptown', 'Midtown'],
    n, p=[0.2, 0.3, 0.2, 0.15, 0.15]
)
house_age  = np.random.randint(1, 80, n)
sqft       = np.random.randint(600, 5000, n)
bedrooms   = np.random.randint(1, 7, n)
bathrooms  = np.random.randint(1, 5, n)
garage     = np.random.choice([0, 1], n, p=[0.3, 0.7])
pool       = np.random.choice([0, 1], n, p=[0.8, 0.2])
condition  = np.random.choice(
    ['Excellent', 'Good', 'Average', 'Poor'],
    n, p=[0.2, 0.4, 0.3, 0.1]
)

neigh_premium = {'Downtown': 50000, 'Suburb': 20000, 'Rural': -10000,
                 'Uptown': 80000,   'Midtown': 30000}
cond_premium  = {'Excellent': 40000, 'Good': 15000, 'Average': 0, 'Poor': -25000}

price = (
    80000
    + sqft       * 120
    + bedrooms   * 8000
    + bathrooms  * 12000
    - house_age  * 500
    + garage     * 20000
    + pool       * 30000
    + np.array([neigh_premium[x] for x in neighborhoods])
    + np.array([cond_premium[x]  for x in condition])
    + np.random.normal(0, 20000, n)
)
price = np.clip(price, 50000, 1_500_000).astype(int)

df = pd.DataFrame({
    'Neighborhood': neighborhoods,
    'HouseAge':     house_age,
    'SqFt':         sqft,
    'Bedrooms':     bedrooms,
    'Bathrooms':    bathrooms,
    'Garage':       garage,
    'Pool':         pool,
    'Condition':    condition,
    'SalePrice':    price,
})

print(f"   Shape  : {df.shape}")
print(f"   Target : SalePrice (USD)")
print(f"\n{df[['SalePrice','SqFt','HouseAge','Bedrooms']].describe().round(0)}\n")

# ── 2. EDA Plots ──────────────────────────────────────────────────────────────
print("🔍 Generating EDA plots …")

# Plot 1 – Target distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df['SalePrice'], bins=50, color='#4C72B0', edgecolor='white')
axes[0].set_title('SalePrice Distribution')
axes[0].set_xlabel('Sale Price ($)')

axes[1].hist(np.log1p(df['SalePrice']), bins=50, color='#55A868', edgecolor='white')
axes[1].set_title('log(SalePrice) Distribution — more normal')
axes[1].set_xlabel('log(Sale Price)')
plt.tight_layout()
plt.savefig('01_target_distribution.png', dpi=120)
plt.close()
print("   Saved: 01_target_distribution.png")

# Plot 2 – Average price by neighborhood
avg_by_neigh = df.groupby('Neighborhood')['SalePrice'].mean().sort_values()
plt.figure(figsize=(8, 4))
avg_by_neigh.plot(kind='barh', color='#4C72B0')
plt.title('Average Sale Price by Neighborhood')
plt.xlabel('Average Price ($)')
plt.tight_layout()
plt.savefig('02_price_by_neighborhood.png', dpi=120)
plt.close()
print("   Saved: 02_price_by_neighborhood.png")

# ── 3. Feature Engineering ────────────────────────────────────────────────────
print("\n🛠️  Feature Engineering …")

df['RoomsPerSqFt']  = df['SqFt'] / (df['Bedrooms'] + df['Bathrooms'] + 1)
df['TotalRooms']    = df['Bedrooms'] + df['Bathrooms']
df['IsNew']         = (df['HouseAge'] < 10).astype(int)

print("   Added: RoomsPerSqFt, TotalRooms, IsNew")

# ── 4. Prepare X, y ───────────────────────────────────────────────────────────
TARGET   = 'SalePrice'
cat_cols = ['Neighborhood', 'Condition']

y = np.log1p(df[TARGET].astype(float))   # log-transform → more normal target
X = df.drop(columns=[TARGET])

cat_indices = [X.columns.get_loc(c) for c in cat_cols]

print(f"\n   Total features : {X.shape[1]}")
print(f"   Categorical    : {len(cat_cols)} → {cat_cols}")
print(f"   Numeric        : {X.shape[1] - len(cat_cols)}")

# ── 5. Train / Val / Test Split ───────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val,  y_train, y_val  = train_test_split(X_train, y_train, test_size=0.12, random_state=42)

print(f"\n   Train : {len(X_train)} | Val : {len(X_val)} | Test : {len(X_test)}")

train_pool = Pool(X_train, y_train, cat_features=cat_indices)
val_pool   = Pool(X_val,   y_val,   cat_features=cat_indices)
test_pool  = Pool(X_test,  y_test,  cat_features=cat_indices)

# ── 6. Train CatBoostRegressor ────────────────────────────────────────────────
print("\n🚀 Training CatBoostRegressor …")

model = CatBoostRegressor(
    iterations            = 1000,
    learning_rate         = 0.05,
    depth                 = 6,
    l2_leaf_reg           = 3,
    loss_function         = 'RMSE',
    eval_metric           = 'RMSE',
    early_stopping_rounds = 80,
    random_seed           = 42,
    verbose               = 200,
)

model.fit(train_pool, eval_set=val_pool, use_best_model=True)
print(f"\n   Best iteration : {model.best_iteration_}")

# ── 7. Evaluate ───────────────────────────────────────────────────────────────
print("\n📊 Evaluation on Test Set")

y_pred = np.expm1(model.predict(test_pool))
y_true = np.expm1(y_test.values)

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae  = mean_absolute_error(y_true, y_pred)
r2   = r2_score(y_true, y_pred)
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

print(f"   RMSE : ${rmse:,.0f}")
print(f"   MAE  : ${mae:,.0f}")
print(f"   R²   : {r2:.4f}")
print(f"   MAPE : {mape:.2f}%")

# Plot 3 – Actual vs Predicted
plt.figure(figsize=(7, 7))
plt.scatter(y_true, y_pred, alpha=0.4, color='#4C72B0', s=20)
mn, mx = y_true.min(), y_true.max()
plt.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect prediction')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.title(f'Actual vs Predicted  |  R² = {r2:.3f}')
plt.legend()
plt.tight_layout()
plt.savefig('03_actual_vs_predicted.png', dpi=120)
plt.close()
print("   Saved: 03_actual_vs_predicted.png")

# Plot 4 – Residuals
residuals = y_true - y_pred
plt.figure(figsize=(8, 4))
plt.scatter(y_pred, residuals, alpha=0.3, color='#DD8452', s=15)
plt.axhline(0, color='red', linewidth=1, linestyle='--')
plt.xlabel('Predicted Price ($)')
plt.ylabel('Residual ($)')
plt.title('Residual Plot')
plt.tight_layout()
plt.savefig('04_residuals.png', dpi=120)
plt.close()
print("   Saved: 04_residuals.png")

# ── 8. Feature Importance ─────────────────────────────────────────────────────
print("\n🌟 Feature Importances")

feat_imp = pd.Series(
    model.get_feature_importance(),
    index=X.columns
).sort_values(ascending=False)

print(feat_imp.to_string())

plt.figure(figsize=(8, 5))
feat_imp.sort_values().plot(kind='barh', color='#4C72B0')
plt.title('Feature Importances (CatBoost)')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('05_feature_importance.png', dpi=120)
plt.close()
print("\n   Saved: 05_feature_importance.png")

# ── 9. Save Model ─────────────────────────────────────────────────────────────
model.save_model('catboost_house_model.cbm')
print("\n✅ Model saved  →  catboost_house_model.cbm")
print("\n🎉 All done! Open the PNG files to see your visualizations.")
