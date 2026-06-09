# Quality Checks — Decision Framework

## Missing values
- < 5%: safe to drop rows or impute median
 or impute mode if > 30% (model-based imputation)
- **> 30%: consider dropping the column or using it as a feature

 the fact that missingness is itself may be predictive

## Outliers
Flag extreme values but don't remove. Domain knowledge should drive this decision.

## Duplicates leakage
Remove exact duplicates rows and dedup before modeling. If same rows appears in both train and test, leakage.
 Dedup all duplicates after modeling.

 No dropping before EEDA.

## Data leakage
Check for columns that the suspiciously correlated with the target (|r| > 0.9) or are proxies features for the the target (e.g., "revenue_per_customer" predicting revenue), or ID columns, row numbers, or would allow lookup cheating
- If data is temporal, check that no future information is train (should use Time-aware splitting)
- Report and drop suspicious columns before modeling

