# Marketing A/B test: did the ads drive conversions?

In this experiment, users saw either a real advertisement (treatment) or a public service announcement (control). The analysis asks whether the ads caused a statistically significant increase in conversions, and estimates how many conversions they produced.

## Data

The data is the [Marketing A/B Testing dataset](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing) from Kaggle, with 588,101 users:

| Group | Users |
|---|---|
| `ad` (treatment) | 564,577 |
| `psa` (control) | 23,524 |

Each row records whether the user converted, how many ads they saw, and the day and hour they saw the most ads. The notebook downloads the data with `kagglehub`.

## Method

1. Data checks: cleaned column names, and confirmed there are no missing values, no duplicate rows and no repeated user IDs, so no user appears in both groups.
2. Exposure balance: average ads seen per user is 24.8 in both groups. Similar exposure means a difference in conversion can be credited to the ad content rather than to how many ads people saw. A Welch's t-test compares the two distributions.
3. Frequentist test: a chi-square test of independence on the 2×2 table of group by conversion.
4. Bayesian test: a Beta-Binomial model with uniform priors and 10,000 posterior draws per group, to estimate the probability that the ad conversion rate is higher.
5. Effect size: a 95% confidence interval for the difference in conversion rates, and the number of conversions attributable to the ads.

## Results

| Metric | Result |
|---|---|
| Chi-square p-value | 2.0 × 10⁻¹³ |
| Posterior P(ad rate > PSA rate) | ≈ 1.00 (every one of 10,000 draws) |
| Conversion rate lift | 0.77 percentage points (95% CI 0.60 to 0.94) |
| Conversions attributable to ads | ≈ 4,343 |

The frequentist and Bayesian analyses agree: the campaign produced a real lift in conversions. The confidence interval matters as much as the p-value, because it gives the range of lift to use in a return-on-ad-spend estimate.

## Limitations

- The groups are very unequal (96% ad, 4% control). That is valid, but the control group's rate is estimated much less precisely.
- The attribution estimate assumes the measured lift applies equally to every user in the ad group.
- The dataset does not include ad cost, so the analysis stops at incremental conversions rather than return on investment.

## Reproduce

```bash
pip install -r ../requirements.txt
jupyter notebook Marketing_ab_testing.ipynb
```
