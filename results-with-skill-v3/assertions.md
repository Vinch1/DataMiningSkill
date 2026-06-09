# Assertions

1. Generated a valid `.ipynb` file
- `analysis.ipynb` was created with `nbformat` and saved in the output directory.
- The notebook includes markdown and code cells following the skill structure.

2. Checks for data leakage or suspiciously high target correlations
- Features with |correlation| > 0.9 against `emission`: 0.
- Highest absolute feature-target correlation: 0.1027.
- Tuned model test R2 on the log target: 0.8681; this is well below the leakage warning threshold of 0.99.

3. Performs missing value and outlier analysis
- Columns with missing values analyzed: 63.
- Missing-indicator features added for modeling: 29.
- IQR-based outlier analysis run across 67 numeric features.

4. Uses sklearn Pipeline/ColumnTransformer for preprocessing
- Modeling uses `Pipeline` and `ColumnTransformer`.
- Numeric branch: median imputation -> correlation-based feature dropping -> scaling.
- Categorical branch: most-frequent imputation -> one-hot encoding.
- Missing-flag columns pass through inside the same preprocessing graph.

5. Trains at least 3 different models
- Models trained: Ridge Regression, Random Forest, Extra Trees.

6. Performs error analysis or shows where the model fails
- `error_analysis.png` shows residual distribution, predicted-vs-actual, residual-vs-predicted, and worst residual cases.
- Worst-case table saved in `model_results.json` with top 15 high-error rows.

7. Explicitly discusses model limitations or what it can't do
- The summary and notebook conclude with limitations on causality, generalization, and heavy-tail prediction difficulty.
