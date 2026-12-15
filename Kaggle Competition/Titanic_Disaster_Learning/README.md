# Titanic survival prediction (Kaggle)

This is an entry for Kaggle's [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) competition, which asks which passengers survived based on ticket class, age, fare, family size and other attributes. It was one of my first machine learning projects. I've kept it as it was, along with a review of what I would change, because the mistakes are instructive.

## Data

| File | Description |
|---|---|
| `train.csv` | 891 passengers with the `Survived` label |
| `test.csv` | 418 passengers to predict (the Kaggle submission set) |

## Method

1. Feature engineering: normalized passenger names, split tickets into a prefix and a number, and tried Keras `Tokenizer` encodings of the name and sex fields.
2. Baseline: a `RandomForestClassifier` (200 trees, max depth 5) scored with the out-of-bag (OOB) estimate.
3. Tuning: `GridSearchCV` over 72 combinations of `max_depth`, `min_samples_leaf` and `n_estimators`, with 2-fold cross-validation scored on accuracy.
4. Interpretation: plotted one tree from the tuned forest and ranked feature importances.
5. Prediction: generated survival predictions for the test set.

## Results

- Baseline OOB accuracy: 0.73
- Best grid-search settings: max depth 10, minimum 10 samples per leaf, 10 trees
- Feature importance: Age 0.51, Fare 0.22, PassengerId 0.20, with the rest below 0.05

## Review: what I would do differently

- Keep the data. `dropna()` removed every passenger with any missing value, mostly because `Cabin` is usually blank, leaving 183 of 891 training rows and predictions for only 87 of the 418 test passengers. Imputing `Age` and dropping the `Cabin` column instead would keep the full dataset.
- Use the strongest predictors. `Sex` was tokenized but left out of the model, even though it is historically the single strongest predictor of survival. `Pclass` was in the model but should be treated as categorical.
- Remove identifiers. `PassengerId` ranked as the third most important feature, which is a sign the model was fitting noise. An ID should never be a feature.
- Validate more carefully. With only 183 rows, 2-fold cross-validation gives a noisy estimate; 5- or 10-fold, repeated, would be more reliable.

## Reproduce

```bash
pip install -r ../../requirements.txt tensorflow
jupyter notebook Titanic_Disaster_RF_Model.ipynb
```

`tensorflow` is needed only for the Keras tokenizer experiment.
