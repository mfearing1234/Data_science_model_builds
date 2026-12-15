# Regression techniques

These reference notebooks cover the main families of linear regression in scikit-learn: what problem each one solves, when to use it, and how it behaves.

| Notebook | Technique | When to use it |
|---|---|---|
| `Ordinary_Least_Squares.ipynb` | Ordinary least squares | Baseline model of the conditional mean |
| `Ridge_Regression_Example.ipynb` | Ridge (L2 penalty) | Many correlated features; shrinks coefficients to reduce variance |
| `Lasso_regression_example.ipynb` | Lasso (L1 penalty) | Feature selection; sets some coefficients to exactly zero |
| `ElasticNet_Reg_example.ipynb` | Elastic net (L1 + L2) | Groups of correlated features, where lasso would pick one arbitrarily; includes lasso and elastic net regularization paths on the diabetes dataset |
| `Quantile_regression_example.ipynb` | Quantile regression | Prediction intervals (for example the 5th to 95th percentile) instead of a single point; holds up under heavy-tailed noise |
| `Robust_Regression_Examples.ipynb` | Robust regression (RANSAC, Huber, Theil-Sen) | Data with outliers that would pull an OLS fit off course |

## Reproduce

```bash
pip install -r ../requirements.txt
jupyter notebook
```
