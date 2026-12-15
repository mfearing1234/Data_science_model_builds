# Yu-Gi-Oh! card price analysis

This exploratory analysis looks at how rarity and printing (the set a card appeared in) affect a Yu-Gi-Oh! card's price, and tests whether a card's market price predicts its set price.

## Data

`yugioh_enriched.csv` holds 799 card listings with name, card type, monster race, set name and code, rarity code, set price and Cardmarket price.

## Notebooks

### Price by rarity and a regression test (`Yu_GI_OH_Card_Forecast.ipynb`)

1. Cleaning: standardized the rarity codes and set missing rarities to Common.
2. Exploration: total and average set price by rarity, shown as a grouped bar chart.
3. Modeling: a linear regression predicting set price from Cardmarket price on 795 complete rows, with both variables standardized and 5-fold cross-validation reporting MSE, MAE and R² for each fold.

Finding: R² ranged from −0.05 to 0.01 across the folds, so Cardmarket price alone has no useful linear relationship with set price. The negative result is useful in itself: price depends on other factors such as rarity, set and collector demand, so a better model would add those features and allow non-linear effects.

### Single-card deep dive (`Yu_GI_OH_Scatter_Plot_Exodia.ipynb`)

This notebook filters to *Exodia the Forbidden One* and plots its price in every set it was printed in, showing how much the value of the same card varies by printing.

## Reproduce

```bash
pip install -r ../requirements.txt
jupyter notebook
```
