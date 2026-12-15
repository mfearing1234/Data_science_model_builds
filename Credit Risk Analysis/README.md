# Credit risk modeling: loan default prediction

This project builds and compares three classifiers that estimate a borrower's probability of default (PD). It explains the strongest model with SHAP and serves all three in an interactive Streamlit app.

## Business context

Lenders estimate expected credit loss as ECL = PD × LGD × EAD: probability of default, times loss given default, times exposure at default. This project models PD, the component that drives approval and pricing decisions for each applicant.

## Data

The data is the [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) from Kaggle: 32,581 loans with applicant age, income, home ownership and employment length; loan amount, grade, intent and interest rate; and credit bureau history. The target is `loan_status`, where 1 means default; 21.8% of loans defaulted. The notebook downloads the data at runtime with `kagglehub`.

## Method

1. Profiled missing values: 895 in `person_emp_length` and 3,116 in `loan_int_rate`. Both were filled with 0.
2. One-hot encoded loan grade, home ownership, loan intent and the prior-default flag.
3. Split the data 80/20, stratified on the target.
4. Trained three models:
   - Logistic regression as an interpretable baseline, also checked with 5-fold cross-validation
   - XGBoost, tuned over learning rate (0.01, 0.1, 0.2) and number of trees (100, 200, 300) with stratified 5-fold cross-validation on the training set only, then scored once on the test set
   - LightGBM with fixed settings (learning rate 0.1, 200 trees)
5. Explained the XGBoost model with feature importance and SHAP summary plots.

## Results

| Model | Test AUC-ROC |
|---|---|
| Logistic regression | 0.849 (5-fold CV mean 0.849) |
| XGBoost (learning rate 0.1, 300 trees; CV AUC on training set 0.948) | 0.954 |
| LightGBM (learning rate 0.1, 200 trees) | 0.954 |

The test AUC for XGBoost is close to its cross-validated AUC (0.954 against 0.948), which suggests the tuning did not overfit. The tree models clearly beat the linear baseline, because they capture interactions between income, loan-to-income ratio, interest rate and loan grade that a linear model cannot.

AUC alone hides a business problem. At the default 0.5 threshold, logistic regression catches only 50% of actual defaults (recall 0.50), with precision of 0.76. A lender would set the threshold from the relative cost of a missed default and a rejected good borrower, not leave it at 0.5.

## Limitations

- Filling missing interest rates and employment lengths with 0 treats "unknown" as an extreme value. Median imputation plus a missing-value indicator would be safer.
- Some raw values are implausible (for example, employment lengths over 100 years) and were left in.
- The app retrains with slightly different settings (unstratified split, scaled logistic regression, 200-tree XGBoost), so its metrics differ a little from the notebook.

## Next steps

- Tune LightGBM with the same cross-validated search used for XGBoost
- Choose a decision threshold from a cost matrix, and handle class imbalance with class weights
- Cap or clean outliers in age and employment length
- Add LGD and EAD models to estimate full expected credit loss

## Streamlit app (`app.py`)

| Page | Contents |
|---|---|
| Data overview | Record count, default rate, data sample, missing-value profile, class balance |
| Model performance | AUC for each model, overlaid ROC curves, classification reports, confusion matrices |
| Predict default risk | Enter an applicant's details to get a default probability from each model and their average |
| Feature importance | Interactive top-N XGBoost feature importance chart |
| SHAP values | SHAP bar and beeswarm plots on an adjustable sample |

## Reproduce

```bash
pip install -r ../requirements.txt
streamlit run app.py                         # interactive app
jupyter notebook credit_risk_analysis.ipynb  # full analysis
```
