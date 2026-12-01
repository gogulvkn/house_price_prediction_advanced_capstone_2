# House Price Prediction (Ames Housing)

End-to-end machine learning project that predicts house sale prices on the Ames Housing (Iowa) dataset, explains what drives price, and recommends good-value houses to buyers.

**Dataset:** 1,460 houses, 79 features + `SalePrice`

## Highlights

- Full exploratory data analysis with insights on missing values, skew, outliers, and correlations
- 9 regression models compared with 5-fold cross-validation and hyperparameter tuning
- **Best model: XGBoost** with R² ≈ 0.935 and MAE ≈ $13.8k on the held-out test set
- Feature-impact analysis using tree importance, permutation importance, and Ridge effect sizes
- Buyer recommender that ranks houses by how far they sell below the model's fair value

## Project Structure

| Section | Content |
|---|---|
| Task 1 | Data analysis report |
| Task 2a | Robust ML model to predict house price |
| Task 2b | Relationship between house features and price |
| Task 3 | Suggestions for the customer (area, price, requirements) |
| Model Comparison Report | Performance of all models and best model for production |
| Report on Challenges Faced | Data challenges, techniques used, and reasoning |

## Approach

**Data cleaning**
- Missing values that mean "feature absent" (pool, alley, fence, garage, basement, fireplace) filled with `None` / 0
- Genuinely missing values (`LotFrontage`, `Electrical`) imputed with median / mode learned from the training set only (no leakage)
- 2 outliers removed (living area above 4,000 sq ft but sold under $300k)

**Feature engineering**
- `TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, `PorchSF`
- Flags: `HasPool`, `HasGarage`, `HasFireplace`, `HasBasement`, `IsRemodeled`
- Ordinal quality columns mapped to numbers (Po < Fa < TA < Gd < Ex)

**Preprocessing**
- Target transformed with `log1p(SalePrice)` (skew 1.88 → 0.12), predictions converted back with `expm1`
- Standard scaling for numeric features, one-hot encoding for categorical features

## Model Results

| Model | Test RMSE (log) | Test MAE ($) | Test R² |
|---|---|---|---|
| **XGBoost** | **0.1154** | **13,794** | **0.9351** |
| ElasticNet | 0.1164 | 14,097 | 0.9302 |
| Gradient Boosting (tuned) | 0.1168 | 14,303 | 0.9291 |
| Lasso | 0.1174 | 13,906 | 0.9326 |
| Ridge | 0.1221 | 14,522 | 0.9256 |
| Linear Regression | 0.1313 | 15,682 | 0.9093 |
| Random Forest | 0.1447 | 16,349 | 0.9009 |

Single run with seed 42. Results may vary slightly with library versions. The top models are close, so regularised linear models (ElasticNet) remain a strong, explainable alternative.

## Key Findings

- **Quality and size dominate price:** `OverallQual` and total living area are the strongest drivers
- **Location matters:** median price ranges from about $88k (MeadowV) to over $300k (StoneBr, NoRidge, NridgHt)
- **Newer houses cost more**, and garage, bathrooms, and kitchen quality add smaller consistent increments
- **Low impact:** sale month/year and miscellaneous features

## Buyer Recommender

The `recommend()` function filters houses by budget, neighborhood, bedrooms, bathrooms, size, garage, quality, and age, then ranks them by **value score** (`fair value − actual price`). Fair values come from out-of-fold predictions, so no house is predicted by a model that saw it.

```python
recommend(budget_max=200000, min_bedrooms=3, min_bathrooms=2,
          min_garage_cars=2, min_quality=5)
```

## Getting Started

**1. Clone the repo**

```bash
git clone <your-repo-url>
cd house-price-prediction
```

**2. Install dependencies**

```bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib joblib jupyter
```

**3. Add the dataset**

Place the Ames Housing CSV at `Data/data.csv`.

**4. Run the notebook**

```bash
jupyter notebook House_Price_Prediction_Project.ipynb
```

The notebook also runs on Google Colab (it mounts Drive automatically when available).

## Using the Saved Model

The notebook saves the model with its preprocessing objects to `models/best_house_price_model.joblib`.

```python
import joblib
import numpy as np

saved = joblib.load("models/best_house_price_model.joblib")
# saved keys: model, medians, modes, scaler, columns
price = np.expm1(saved["model"].predict(X_new_preprocessed))
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, seaborn, matplotlib, joblib

## Future Work

- Stack several models
- Add external data (schools, crime, interest rates)
- Check performance by price band
