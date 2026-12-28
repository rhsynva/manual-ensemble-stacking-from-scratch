# Manual Stacking Regression

A stacking ensemble for regression with manually implemented out-of-fold (OOF) logic and a linear meta-model solved with NumPy. Base models come from scikit-learn, but `StackingRegressor` is not used.

## Dataset

Boston Housing (506 rows, 13 features). The target `MEDV` is the median home value in $1000s. The data is in `housing.csv` (whitespace-separated, no header).

> This dataset has known ethical issues (the `B` feature is derived from race). It is used here for learning purposes only.

## Workflow

1. **Exploration:** missing value check, summary statistics, `ZN` distribution and a correlation heatmap.
2. **Split:** 80% training and 20% test (`random_state=42`).
3. **Base models:**
   - K-Nearest Neighbors (`n_neighbors=5`)
   - Support Vector Regressor (`kernel='rbf'`)
   - Decision Tree (`max_depth=5`)
4. **Manual 6-fold OOF predictions:** each model is trained on 5 folds and predicts the remaining one, so the meta-model never learns from predictions made on a base model's own training rows. The scaler is fitted on the 5 training folds only. Test predictions are averaged over the 6 fold models.
5. **Meta-model:** linear regression with a bias term, solved with the normal equation using `numpy.linalg.pinv`:

   $$\beta = (X^{T}X)^{+}X^{T}y$$

6. **Sanity check:** the predictions match scikit-learn's `LinearRegression`.

## Results

Test set of 102 rows:

| Model | MSE | RMSE | MAE | R² |
|---|---|---|---|---|
| KNN | 22.106 | 4.702 | 2.681 | 0.699 |
| SVR | 27.642 | 5.258 | 2.833 | 0.623 |
| Decision Tree | 12.945 | 3.598 | 2.421 | 0.823 |
| **Stacking** | **12.083** | **3.476** | **2.236** | **0.835** |

Stacking performed better than each base model on all four metrics. The improvement over the Decision Tree is modest.

## Limitations

- Results come from a single train-test split of a small dataset, so they can change considerably with another split.
- Base model hyperparameters are fixed and not tuned.

## How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Manual_Stacking.ipynb
```

Keep `housing.csv` in the same folder as the notebook.

## Technologies

Python, NumPy, pandas, scikit-learn, Matplotlib, Seaborn

3.Pandas for data manipulation

4.Scikit-learn for base model algorithms and preprocessing

5.Matplotlib and Seaborn for data visualization.
