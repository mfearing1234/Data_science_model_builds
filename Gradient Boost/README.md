# Feature transformations with tree ensembles

This study uses tree ensembles as feature transformers rather than as classifiers. Each sample is mapped to the leaf it reaches in every tree, the leaf indices are one-hot encoded into a sparse, high-dimensional representation, and a logistic regression is trained on top. The same idea underlies well-known click-through-rate models that combine gradient-boosted trees with logistic regression.

The notebook adapts and extends an example from the scikit-learn ensemble documentation.

## Setup

The data is a synthetic binary classification set of 80,000 samples (`make_classification`), split three ways:

- one part to train the tree ensembles
- a separate part to train the logistic regressions, so they are not fit on the same data that shaped the trees
- a held-out test set

Five models are compared:

| Model | Description |
|---|---|
| Random forest | Standalone ensemble classifier |
| Gradient boosting | Standalone boosted ensemble |
| Random trees embedding + LR | Unsupervised `RandomTreesEmbedding` feeding a logistic regression |
| Random forest embedding + LR | One-hot encoded random forest leaf indices feeding a logistic regression |
| Gradient boosting embedding + LR | One-hot encoded gradient boosting leaf indices feeding a logistic regression |

The pipelines use scikit-learn's `Pipeline`, `FunctionTransformer` and `OneHotEncoder`. All five models are evaluated with ROC curves, plus a zoomed view of the top-left corner where they differ most.

## Takeaway

The tree embeddings let a linear model capture feature interactions it cannot learn from the raw features. The ROC comparison shows how each embedding pipeline performs against the ensemble it was built from.

## Reproduce

```bash
pip install -r ../requirements.txt
jupyter notebook Gradient_Boost_Feature_Transformations_Ensemble_Trees.ipynb
```
