# Titanic survival prediction (Kaggle)

This is an entry for Kaggle's [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) competition, which asks which passengers survived based on ticket class, age, fare, family size and other attributes. It was one of my first machine learning projects. I've since fixed its biggest flaw, which was dropping most of the data, and kept a review of what I would still change.

## Data

| File | Description |
|---|---|
| `train.csv` | 891 passengers with the `Survived` label |
| `test.csv` | 418 passengers to predict (the Kaggle submission set) |

## Method

1. Missing values: dropped the `Cabin` column, which is blank for 77% of passengers, and filled missing `Age`, `Fare` and `Embarked` with the training-set median or most common value. The same fill values are applied to the test set, so no passenger is dropped.
2. Feature engineering: normalized passenger names, split tickets into a prefix and a number, and tried Keras `Tokenizer` encodings of the name and sex fields.
3. Baseline: a `RandomForestClassifier` (200 trees, max depth 5) scored with the out-of-bag (OOB) estimate.
4. Tuning: `GridSearchCV` over 72 combinations of `max_depth`, `min_samples_leaf` and `n_estimators`, with 2-fold cross-validation scored on accuracy.
5. Interpretation: plotted one tree from the tuned forest and ranked feature importances.
6. Prediction: generated survival predictions for all 418 test passengers.

## Results

- Baseline OOB accuracy: 0.72 on all 891 passengers
- Best grid-search settings: max depth 10, minimum 20 samples per leaf, 10 trees
- Feature importance: Pclass 0.42, Fare 0.21, Age 0.14, PassengerId 0.10, SibSp 0.08, Parch 0.05

An earlier version dropped every row with a missing value, which left 183 of 891 training passengers and predictions for only 87 of 418 test passengers. That version reported a slightly higher OOB accuracy (0.73), but it came from a small, unrepresentative subset: passengers with a recorded cabin were mostly first class. The 0.72 on the full data is the more trustworthy figure.

## Review: what I would do differently

- Use the strongest predictors. `Sex` was tokenized but left out of the model, even though it is historically the single strongest predictor of survival. `Pclass` was in the model but should be treated as categorical.
- Remove identifiers. `PassengerId` still carries 10% of the feature importance, which means the model is fitting noise. An ID should never be a feature.
- Validate more carefully. 2-fold cross-validation gives a noisy estimate; repeated 5- or 10-fold would be more reliable.
- Impute by group. Filling `Age` with one overall median ignores that age differs by title and class; a median per title (Mr, Mrs, Miss, Master) would be more accurate.

## Reproduce

```bash
pip install -r ../../requirements.txt tensorflow tf-keras
jupyter notebook Titanic_Disaster_RF_Model.ipynb
```

`tensorflow` and `tf-keras` are needed only for the Keras tokenizer experiment. Keras 3 removed the text `Tokenizer`, so the notebook imports it from `tf-keras`.
