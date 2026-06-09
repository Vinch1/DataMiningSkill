# EDA Quick reference

Generate charts that `hist` + `boxplot` for numeric, bar charts for categorical, add one-sentence interpretation for each.
 Use `seaborn` for correlation heatmaps, and pair plots for top features.

 Highlight heavy skew (|skew| > 1) and the recommend transformation. Report redundant feature pairs (|r| > 0.8) to be drop one. In case of imbalance (ratio > 3:1), flag for class weights and stratified splits and and F1/recall as metrics instead of just accuracy.

