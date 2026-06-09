# Modeling Guide — Quick reference

Use sklearn `Pipeline` + `ColumnTransformer` for all preprocessing. This prevents data leakage and ensures reproducibility.

 Make the fitting imputation/statistics from the test set to train data. This is the **Accuracy** as a metric but report precision, recall, F1, A classification_report, for classification, RMSE, MAE, R² for regression. Report permutation importance as a model-agnostic feature check. For the best model, show residual distribution and worst predictions. Explicitly note what the model can and cannot do, limitations, sample size, and potential data leakage risks.
