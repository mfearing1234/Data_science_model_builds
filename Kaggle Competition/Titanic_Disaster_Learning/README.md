# Titanic survival prediction (Kaggle)

This is an entry for Kaggle's [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) competition, which asks which passengers survived based on ticket class, age, fare, family size and other attributes. It was one of my first machine learning projects. I've since fixed its biggest flaws (dropping most of the data, leaving out passenger sex and using the passenger ID as a feature) and kept a review of what I would still change.

## Data

| File | Description |
|---|---|
| `train.csv` | 891 passengers with the `Survived` label |
| `test.csv` | 418 passengers to predict (the Kaggle submission set) |

## Method

1. Missing values: dropped the `Cabin` column, which is blank for 77% of passengers, and filled missing `Age`, `Fare` and `Embarked` with the training-set median or most common value. The same fill values are applied to the test set, so no passenger is dropped.
2. Feature engineering: encoded sex as a binary `Sex_male` feature, excluded `PassengerId` because it is an identifier, normalized passenger names, split tickets into a prefix and a number, and tried Keras `Tokenizer` encodings of the name and sex fields. The model uses `Pclass`, `Age`, `SibSp`, `Parch`, `Fare` and `Sex_male`.
3. Baseline: a `RandomForestClassifier` (200 trees, max depth 5) scored with the out-of-bag (OOB) estimate.
4. Tuning: `GridSearchCV` over 72 combinations of `max_depth`, `min_samples_leaf` and `n_estimators`, with 2-fold cross-validation scored on accuracy.
5. Interpretation: plotted one tree from the tuned forest and ranked feature importances.
6. Prediction: generated survival predictions for all 418 test passengers.

## Results

- Baseline OOB accuracy: 0.82 on all 891 passengers
- Best grid-search settings: max depth 20, minimum 5 samples per leaf, 25 trees
- Feature importance: Sex_male 0.43, Fare 0.23, Pclass 0.14, Age 0.14, Parch 0.04, SibSp 0.03

Adding sex and removing the passenger ID raised OOB accuracy from 0.72 to 0.82. Sex is now the strongest predictor, which matches the history of the disaster ("women and children first").

An earlier version dropped every row with a missing value, which left 183 of 891 training passengers and predictions for only 87 of 418 test passengers. That version reported a slightly higher OOB accuracy (0.73), but it came from a small, unrepresentative subset: passengers with a recorded cabin were mostly first class. The 0.72 on the full data is the more trustworthy figure.

## Review: what I would do differently

- Treat `Pclass` as categorical. It is used as a number, which assumes the gap between first and second class equals the gap between second and third.
- Use the name field. A passenger's title (Mr, Mrs, Miss, Master) carries information about age, sex and status that the tokenizer experiment never fed into the model.
- Validate more carefully. 2-fold cross-validation gives a noisy estimate; repeated 5- or 10-fold would be more reliable.
- Impute by group. Filling `Age` with one overall median ignores that age differs by title and class; a median per title (Mr, Mrs, Miss, Master) would be more accurate.

## Reproduce

```bash
pip install -r ../../requirements.txt tensorflow tf-keras
jupyter notebook Titanic_Disaster_RF_Model.ipynb
```

`tensorflow` and `tf-keras` are needed only for the Keras tokenizer experiment. Keras 3 removed the text `Tokenizer`, so the notebook imports it from `tf-keras`.
