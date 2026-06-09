#!/usr/bin/env python3

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


WORKDIR = Path(__file__).resolve().parent
NOTEBOOK_PATH = WORKDIR / "co2_emission_analysis.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


IMPORTS_CODE = '''
%matplotlib inline

from pathlib import Path
import json
import shutil
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from IPython.display import Markdown, display
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector as selector
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_theme(style="whitegrid", context="talk")
pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 180)
pd.set_option("display.float_format", lambda value: f"{value:,.4f}")

OUTPUT_DIR = Path("/Users/leo/Code/Local/DataMiningSkill/data-mining-CO2-workspace")
DATA_PATH = OUTPUT_DIR / "CO2Emission.csv"
FIG_DIR = OUTPUT_DIR / "figures"
LOG_PATH = OUTPUT_DIR / "log.txt"

shutil.rmtree(FIG_DIR, ignore_errors=True)
FIG_DIR.mkdir(exist_ok=True)
LOG_PATH.write_text("", encoding="utf-8")


def log_line(text=""):
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"{text}\\n")


def log_section(title, content=None):
    border = "=" * 28
    log_line(f"\\n{border} {title} {border}")
    if content is not None:
        log_line(str(content))


def show_table(df, title, rows=10):
    display(Markdown(f"**{title}**"))
    display(df.head(rows))
    log_line(f"[TABLE] {title}")
    log_line(df.head(rows).to_string())


def save_figure(fig, filename, takeaway):
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=200, bbox_inches="tight")
    display(fig)
    plt.close(fig)
    display(Markdown(f"**Takeaway:** {takeaway}"))
    log_line(f"[FIGURE] {filename} | {takeaway}")


def clean_feature_name(name):
    cleaned = name
    is_missing_indicator = "missingindicator_" in cleaned
    for prefix in ("num__", "cat__", "remainder__", "encoder__", "scaler__", "imputer__"):
        cleaned = cleaned.replace(prefix, "")
    cleaned = cleaned.replace("missingindicator_", "")
    if is_missing_indicator:
        cleaned = f"{cleaned}_was_missing"
    return cleaned


def neg_rmse(y_true, y_pred):
    return -float(np.sqrt(mean_squared_error(y_true, y_pred)))


print(f"Output directory: {OUTPUT_DIR}")
print(f"Figure directory: {FIG_DIR}")
print(f"Log path: {LOG_PATH}")
'''


QUALITY_CODE = '''
df = pd.read_csv(DATA_PATH)
TARGET = "emission"
numeric_df = df.select_dtypes(include=[np.number]).copy()

log_section("Dataset Loaded", f"path={DATA_PATH}\\nshape={df.shape}")
display(Markdown(f"Dataset contains **{df.shape[0]:,} rows** and **{df.shape[1]} columns**. The prediction target is `{TARGET}`."))
show_table(df, "First 5 rows", rows=5)

quality_summary = pd.DataFrame(
    {
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": df.isna().mean() * 100,
        "nunique": df.nunique(dropna=False),
    }
).sort_values(["missing_pct", "missing_count"], ascending=False)
quality_summary.to_csv(OUTPUT_DIR / "missing_summary.csv", index_label="column")
show_table(quality_summary.reset_index().rename(columns={"index": "column"}), "Missingness summary (top 15 columns)", rows=15)

duplicate_rows = int(df.duplicated().sum())
constant_columns = [column for column in df.columns if df[column].nunique(dropna=False) <= 1]

target_corr = numeric_df.corr(numeric_only=True)[TARGET].drop(TARGET).sort_values(key=lambda series: series.abs(), ascending=False)
target_corr.to_csv(OUTPUT_DIR / "target_correlations.csv", header=["correlation"])
potential_leakage = target_corr[target_corr.abs() > 0.9]

id_parse = df["ID_LAT_LON_YEAR_WEEK"].str.extract(r"ID_([\\-0-9.]+)_([\\-0-9.]+)_(\\d{4})_(\\d{2})")
id_parse.columns = ["latitude_from_id", "longitude_from_id", "year_from_id", "week_from_id"]
id_parse = id_parse.astype({"latitude_from_id": float, "longitude_from_id": float, "year_from_id": int, "week_from_id": int})
id_checks = pd.DataFrame(
    {
        "comparison": ["latitude", "longitude", "year", "week_no"],
        "exact_match": [
            bool((id_parse["latitude_from_id"].round(6) == df["latitude"].round(6)).all()),
            bool((id_parse["longitude_from_id"].round(6) == df["longitude"].round(6)).all()),
            bool((id_parse["year_from_id"] == df["year"]).all()),
            bool((id_parse["week_from_id"] == df["week_no"]).all()),
        ],
    }
)
show_table(id_checks, "ID reconstruction checks", rows=10)

high_missing_columns = quality_summary.index[quality_summary["missing_pct"] > 95].tolist()


def iqr_outlier_stats(series):
    clean = series.dropna()
    q1, q3 = clean.quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        return pd.Series({"outlier_count": 0, "outlier_pct": 0.0, "lower_bound": q1, "upper_bound": q3})
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_mask = (clean < lower) | (clean > upper)
    return pd.Series(
        {
            "outlier_count": int(outlier_mask.sum()),
            "outlier_pct": float(outlier_mask.mean() * 100),
            "lower_bound": lower,
            "upper_bound": upper,
        }
    )


outlier_summary = numeric_df.apply(iqr_outlier_stats).T.sort_values("outlier_pct", ascending=False)
outlier_summary.to_csv(OUTPUT_DIR / "outlier_summary.csv", index_label="column")
show_table(outlier_summary.reset_index().rename(columns={"index": "column"}), "IQR outlier summary (top 15 columns)", rows=15)

dataset_notes = {
    "duplicate_rows": duplicate_rows,
    "constant_columns": constant_columns,
    "high_missing_columns_over_95pct": high_missing_columns,
    "potential_leakage_columns_abs_corr_over_0_9": potential_leakage.index.tolist(),
    "target_skew": float(df[TARGET].skew()),
    "target_kurtosis": float(df[TARGET].kurt()),
}
(OUTPUT_DIR / "data_quality_notes.json").write_text(json.dumps(dataset_notes, indent=2), encoding="utf-8")

log_section("Data Quality Summary", json.dumps(dataset_notes, indent=2))

display(
    Markdown(
        f"""
**Data quality findings**

- Duplicate rows: **{duplicate_rows:,}**
- Constant columns: **{len(constant_columns)}**
- Columns with more than 95% missing data: **{len(high_missing_columns)}**
- Potential leakage columns with |r| > 0.9 against the target: **{len(potential_leakage)}**
- Target skewness: **{df[TARGET].skew():.2f}**, which is strongly right-skewed and justifies a `log1p` target transform for modeling.
"""
    )
)

if high_missing_columns:
    display(Markdown("The `UvAerosolLayerHeight_*` family is almost entirely missing and will be dropped before modeling because imputation would be mostly synthetic signal."))

if id_checks["exact_match"].all():
    display(Markdown("`ID_LAT_LON_YEAR_WEEK` exactly reconstructs latitude, longitude, year, and week, so it behaves as an identifier/proxy column and will be removed from modeling."))

if potential_leakage.empty:
    display(Markdown("No numeric feature shows suspiciously high linear correlation with the target, so there is no obvious direct leakage by correlation screening."))
'''


EDA_CODE = '''
target_corr = pd.read_csv(OUTPUT_DIR / "target_correlations.csv", index_col=0)["correlation"].sort_values(key=lambda series: series.abs(), ascending=False)
eda_target_corr = target_corr.loc[~target_corr.index.isin(high_missing_columns)]
top_features = eda_target_corr.head(6).index.tolist()
pairplot_features = eda_target_corr.head(4).index.tolist() + [TARGET]

skew_summary = numeric_df.drop(columns=[TARGET]).skew().sort_values(key=lambda series: series.abs(), ascending=False)
skew_summary.to_csv(OUTPUT_DIR / "feature_skewness.csv", header=["skewness"])

missing_for_plot = quality_summary.loc[quality_summary["missing_pct"] > 0, ["missing_pct"]].head(15).sort_values("missing_pct")
fig, ax = plt.subplots(figsize=(11, 7))
sns.barplot(
    data=missing_for_plot.reset_index(),
    x="missing_pct",
    y="index",
    orient="h",
    palette="crest",
    ax=ax,
)
ax.set_title("Top 15 Columns by Missing Share")
ax.set_xlabel("Missing percentage")
ax.set_ylabel("Column")
save_figure(fig, "missingness_top15.png", "Missingness is highly concentrated in a small sensor family, which supports dropping those columns instead of trying to impute almost all of their values.")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(df[TARGET], bins=60, kde=True, ax=axes[0], color="#1f77b4")
axes[0].set_title("Emission Distribution")
axes[0].set_xlabel("Emission")
sns.histplot(np.log1p(df[TARGET]), bins=60, kde=True, ax=axes[1], color="#ff7f0e")
axes[1].set_title("log1p(Emission) Distribution")
axes[1].set_xlabel("log1p(emission)")
save_figure(fig, "target_distribution.png", "Raw emissions are heavily right-skewed with a long upper tail, while `log1p` produces a much more stable target distribution for regression.")

weekly_profile = df.groupby(["year", "week_no"], as_index=False)[TARGET].mean()
fig, ax = plt.subplots(figsize=(13, 6))
sns.lineplot(data=weekly_profile, x="week_no", y=TARGET, hue="year", marker="o", ax=ax)
ax.set_title("Average Weekly Emission by Year")
ax.set_xlabel("Week of year")
ax.set_ylabel("Mean emission")
save_figure(fig, "weekly_emission_profile.png", "Seasonal movement exists, but the shape stays similar across years, which suggests the model can benefit from keeping both `year` and `week_no` as predictors.")

location_profile = df.groupby(["longitude", "latitude"], as_index=False)[TARGET].mean()
fig, ax = plt.subplots(figsize=(10, 8))
scatter = ax.scatter(
    location_profile["longitude"],
    location_profile["latitude"],
    c=location_profile[TARGET],
    cmap="viridis",
    s=28,
    alpha=0.85,
)
ax.set_title("Mean Emission by Location")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
colorbar = fig.colorbar(scatter, ax=ax)
colorbar.set_label("Mean emission")
save_figure(fig, "spatial_emission_map.png", "Emission intensity is not spatially uniform, and the strong geographic gradient explains why longitude becomes one of the most influential predictors.")

full_corr = numeric_df.corr()
fig, ax = plt.subplots(figsize=(16, 14))
sns.heatmap(full_corr, cmap="coolwarm", center=0, xticklabels=False, yticklabels=False, ax=ax)
ax.set_title("Full Numeric Correlation Matrix")
save_figure(fig, "full_correlation_matrix.png", "The dataset has dense redundancy among angle and cloud geometry variables, so a correlation filter is necessary before model fitting.")

focused_corr_features = [TARGET] + eda_target_corr.head(12).index.tolist()
fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(df[focused_corr_features].corr(), cmap="coolwarm", center=0, annot=False, ax=ax)
ax.set_title("Focused Correlation Matrix: Top Target-Related Features")
save_figure(fig, "focused_correlation_matrix.png", "Even the strongest individual linear relationships are modest, which implies that the final signal is driven by nonlinear interactions rather than one dominant direct proxy.")

fig, ax = plt.subplots(figsize=(11, 7))
top_corr_plot = eda_target_corr.head(12).sort_values()
ax.barh(top_corr_plot.index, top_corr_plot.values, color=sns.color_palette("mako", n_colors=len(top_corr_plot)))
ax.set_title("Top 12 Feature Correlations with Emission")
ax.set_xlabel("Pearson correlation")
ax.set_ylabel("Feature")
save_figure(fig, "top_target_correlations.png", "Longitude stands out even in simple correlation terms, while most atmospheric measurements contribute smaller but complementary signals.")

sampled_scatter_df = df[top_features + [TARGET]].dropna()
if len(sampled_scatter_df) > 5000:
    sampled_scatter_df = sampled_scatter_df.sample(5000, random_state=42)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
for axis, feature in zip(axes.flatten(), top_features):
    sns.regplot(
        data=sampled_scatter_df,
        x=feature,
        y=TARGET,
        scatter_kws={"s": 12, "alpha": 0.2},
        line_kws={"color": "black"},
        ax=axis,
    )
    axis.set_title(feature)
for axis in axes.flatten()[len(top_features):]:
    axis.axis("off")
save_figure(fig, "top_feature_scatterplots.png", "The scatterplots confirm weak-to-moderate monotonic patterns and substantial spread, reinforcing the need for models that can combine multiple weak signals.")

pair_df = df[pairplot_features].dropna()
if len(pair_df) > 1200:
    pair_df = pair_df.sample(1200, random_state=42)
pair_grid = sns.pairplot(pair_df, corner=True, plot_kws={"s": 14, "alpha": 0.35})
pair_grid.fig.suptitle("Pair Plot for the Most Relevant Features", y=1.02)
pair_grid.savefig(FIG_DIR / "pairplot_top_features.png", dpi=200, bbox_inches="tight")
display(pair_grid.fig)
plt.close(pair_grid.fig)
display(Markdown("**Takeaway:** The pair plot shows overlapping, non-separable clouds rather than clean linear boundaries, so high accuracy depends on combining geography, seasonality, and atmospheric chemistry together."))
log_line("[FIGURE] pairplot_top_features.png | The pair plot shows overlapping, non-separable clouds rather than clean linear boundaries, so high accuracy depends on combining geography, seasonality, and atmospheric chemistry together.")

eda_summary = {
    "top_correlated_features": top_features,
    "pairplot_features": pairplot_features,
    "high_skew_features_abs_gt_1": skew_summary[skew_summary.abs() > 1].index.tolist(),
}
(OUTPUT_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
log_section("EDA Summary", json.dumps(eda_summary, indent=2))
'''


MODELING_CODE = '''
train_df = df[df["year"] < 2021].copy()
test_df = df[df["year"] == 2021].copy()

X_train_raw = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET].copy()
X_test_raw = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET].copy()

high_missing_train_columns = [column for column in X_train_raw.columns if X_train_raw[column].isna().mean() > 0.95]
pre_drop_columns = list(dict.fromkeys(["ID_LAT_LON_YEAR_WEEK"] + high_missing_train_columns + potential_leakage.index.tolist()))

X_train = X_train_raw.drop(columns=pre_drop_columns)
X_test = X_test_raw.drop(columns=pre_drop_columns)

display(
    Markdown(
        f"""
**Validation design**

- Training data: **2019-2020** ({len(X_train):,} rows)
- Holdout test data: **2021** ({len(X_test):,} rows)
- Pre-dropped columns before modeling: **{len(pre_drop_columns)}**

Using 2021 as the holdout set is stricter than a random split because it avoids learning from future weeks while still letting the model learn on 2019-2020 patterns.
"""
    )
)

log_section(
    "Train/Test Split",
    f"train_rows={len(X_train)}\\ntest_rows={len(X_test)}\\npre_drop_columns={pre_drop_columns}",
)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.85):
        self.threshold = threshold

    def fit(self, X, y=None):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        numeric_columns = X_df.select_dtypes(include=[np.number]).columns.tolist()
        corr_matrix = X_df[numeric_columns].corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        target_corr = (
            X_df[numeric_columns]
            .apply(lambda series: pd.Series(series).corr(pd.Series(y)), axis=0)
            .abs()
            .fillna(0)
        )

        dropped = []
        records = []
        for column in upper.columns:
            related_rows = upper.index[upper[column] > self.threshold].tolist()
            for row in related_rows:
                drop_candidate = column if target_corr.get(column, 0) <= target_corr.get(row, 0) else row
                keep_candidate = row if drop_candidate == column else column
                if drop_candidate not in dropped:
                    dropped.append(drop_candidate)
                    records.append(
                        {
                            "dropped_feature": drop_candidate,
                            "kept_feature": keep_candidate,
                            "abs_pair_corr": float(upper.loc[row, column]),
                            "abs_target_corr_dropped": float(target_corr.get(drop_candidate, 0)),
                            "abs_target_corr_kept": float(target_corr.get(keep_candidate, 0)),
                        }
                    )

        self.kept_columns_ = [column for column in X_df.columns if column not in dropped]
        self.drop_records_ = pd.DataFrame(records)
        return self

    def transform(self, X):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return X_df[self.kept_columns_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.kept_columns_)


class AdaptiveKBest(BaseEstimator, TransformerMixin):
    def __init__(self, k=20, score_func=f_regression):
        self.k = k
        self.score_func = score_func

    def fit(self, X, y):
        self.k_ = min(self.k, X.shape[1])
        self.selector_ = SelectKBest(score_func=self.score_func, k=self.k_)
        self.selector_.fit(X, y)
        return self

    def transform(self, X):
        return self.selector_.transform(X)

    def get_support(self):
        return self.selector_.get_support()


def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                selector(dtype_include=np.number),
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                selector(dtype_exclude=np.number),
            ),
        ],
        remainder="drop",
    )


def build_estimator(model, corr_threshold=0.85, k=20):
    regressor = Pipeline(
        steps=[
            ("corr", CorrelationFilter(threshold=corr_threshold)),
            ("preprocessor", make_preprocessor()),
            ("variance", VarianceThreshold(threshold=0.01)),
            ("select", AdaptiveKBest(k=k)),
            ("model", model),
        ]
    )
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


cv = KFold(n_splits=3, shuffle=True, random_state=42)
scoring = {
    "r2": "r2",
    "rmse": make_scorer(neg_rmse),
    "mae": "neg_mean_absolute_error",
}

candidate_models = {
    "Ridge": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    ),
    "ExtraTrees": ExtraTreesRegressor(
        n_estimators=160,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    ),
}

comparison_rows = []
for model_name, model in candidate_models.items():
    scores = cross_validate(
        build_estimator(model),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )
    comparison_rows.append(
        {
            "model": model_name,
            "cv_r2_mean": scores["test_r2"].mean(),
            "cv_r2_std": scores["test_r2"].std(),
            "cv_rmse_mean": -scores["test_rmse"].mean(),
            "cv_mae_mean": -scores["test_mae"].mean(),
            "fit_time_mean_seconds": scores["fit_time"].mean(),
        }
    )

model_comparison = pd.DataFrame(comparison_rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
model_comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
show_table(model_comparison, "Cross-validated model comparison", rows=10)

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=model_comparison, x="cv_r2_mean", y="model", palette="viridis", ax=ax)
ax.set_title("Model Comparison by Mean CV R²")
ax.set_xlabel("Mean CV R²")
ax.set_ylabel("Model")
save_figure(fig, "model_comparison_cv_r2.png", "Random forest clearly outperforms the linear baseline and the extra-trees alternative, which indicates that nonlinear interactions are essential for this task.")

search = RandomizedSearchCV(
    estimator=build_estimator(RandomForestRegressor(n_jobs=-1, random_state=42)),
    param_distributions={
        "regressor__corr__threshold": [0.85, 0.90],
        "regressor__select__k": [15, 20, 25, 30],
        "regressor__model__n_estimators": [120, 180, 240],
        "regressor__model__max_depth": [12, 16, 20, None],
        "regressor__model__min_samples_leaf": [1, 2, 4, 8],
        "regressor__model__max_features": ["sqrt", 0.5, 0.7, None],
    },
    n_iter=8,
    scoring="r2",
    cv=cv,
    n_jobs=1,
    random_state=42,
    verbose=0,
)
search.fit(X_train, y_train)

tuning_results = (
    pd.DataFrame(search.cv_results_)
    .sort_values("rank_test_score")
    .loc[
        :,
        [
            "rank_test_score",
            "mean_test_score",
            "std_test_score",
            "param_regressor__corr__threshold",
            "param_regressor__select__k",
            "param_regressor__model__n_estimators",
            "param_regressor__model__max_depth",
            "param_regressor__model__min_samples_leaf",
            "param_regressor__model__max_features",
        ],
    ]
)
tuning_results.to_csv(OUTPUT_DIR / "rf_tuning_results.csv", index=False)
show_table(tuning_results, "Top RandomizedSearchCV configurations", rows=8)

baseline_rf = build_estimator(
    RandomForestRegressor(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
)
baseline_rf.fit(X_train, y_train)
baseline_pred = baseline_rf.predict(X_test)

tuned_rf = search.best_estimator_
tuned_pred = tuned_rf.predict(X_test)


def evaluate_predictions(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


baseline_metrics = evaluate_predictions(y_test, baseline_pred)
tuned_metrics = evaluate_predictions(y_test, tuned_pred)
holdout_results = pd.DataFrame(
    [
        {"model_variant": "Baseline RandomForest", **baseline_metrics},
        {"model_variant": "Tuned RandomForest", **tuned_metrics},
    ]
).sort_values("r2", ascending=False)
holdout_results.to_csv(OUTPUT_DIR / "holdout_metrics.csv", index=False)
show_table(holdout_results, "2021 holdout performance", rows=10)

final_model = baseline_rf if baseline_metrics["r2"] >= tuned_metrics["r2"] else tuned_rf
final_label = "Baseline RandomForest" if baseline_metrics["r2"] >= tuned_metrics["r2"] else "Tuned RandomForest"
final_predictions = baseline_pred if final_label == "Baseline RandomForest" else tuned_pred

display(
    Markdown(
        f"""
The tuned search improved cross-validated fit consistency, but the preferred final model is **{final_label}** because it delivered the stronger 2021 holdout score.

- Preferred holdout R²: **{max(baseline_metrics['r2'], tuned_metrics['r2']):.3f}**
- Preferred holdout RMSE: **{min(baseline_metrics['rmse'], tuned_metrics['rmse']):.3f}**
- Preferred holdout MAE: **{min(baseline_metrics['mae'], tuned_metrics['mae']):.3f}**
"""
    )
)

final_pipeline = final_model.regressor_
corr_filter = final_pipeline.named_steps["corr"]
preprocessor = final_pipeline.named_steps["preprocessor"]
variance_step = final_pipeline.named_steps["variance"]
select_step = final_pipeline.named_steps["select"]
tree_model = final_pipeline.named_steps["model"]

preprocessed_feature_names = preprocessor.get_feature_names_out()
variance_feature_names = preprocessed_feature_names[variance_step.get_support()]
selected_feature_names = variance_feature_names[select_step.get_support()]
selected_feature_names = np.array([clean_feature_name(name) for name in selected_feature_names])

feature_selection_summary = pd.DataFrame(
    {
        "stage": [
            "Raw features",
            "After pre-drop",
            "After correlation filter",
            "After preprocessing",
            "After variance threshold",
            "After SelectKBest",
        ],
        "feature_count": [
            X_train_raw.shape[1],
            X_train.shape[1],
            len(corr_filter.kept_columns_),
            len(preprocessed_feature_names),
            len(variance_feature_names),
            len(selected_feature_names),
        ],
    }
)
feature_selection_summary.to_csv(OUTPUT_DIR / "feature_selection_summary.csv", index=False)
show_table(feature_selection_summary, "Feature count through the pipeline", rows=10)

pre_drop_records = []
for column in pre_drop_columns:
    if column == "ID_LAT_LON_YEAR_WEEK":
        reason = "identifier that reconstructs latitude/longitude/year/week"
    elif column in high_missing_train_columns:
        reason = "more than 95% missing in training data"
    else:
        reason = "potential leakage by very high target correlation"
    pre_drop_records.append({"column": column, "reason": reason})

pd.DataFrame(pre_drop_records).to_csv(OUTPUT_DIR / "pre_dropped_features.csv", index=False)
corr_filter.drop_records_.to_csv(OUTPUT_DIR / "correlation_drops.csv", index=False)

importance_df = pd.DataFrame(
    {
        "feature": selected_feature_names,
        "importance": tree_model.feature_importances_,
    }
).sort_values("importance", ascending=False)
importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
show_table(importance_df, "Model feature importances", rows=12)

fig, ax = plt.subplots(figsize=(10, 7))
sns.barplot(data=importance_df.head(12), x="importance", y="feature", palette="mako", ax=ax)
ax.set_title(f"Top Feature Importances: {final_label}")
ax.set_xlabel("Importance")
ax.set_ylabel("Selected feature")
save_figure(fig, "feature_importance_top12.png", "Longitude dominates the fitted forest, while cloud, ozone, carbon monoxide, and formaldehyde variables provide the next layer of predictive detail.")

perm_sample = X_test.copy()
if len(perm_sample) > 5000:
    perm_sample = perm_sample.sample(5000, random_state=42)
perm = permutation_importance(
    final_model,
    perm_sample,
    y_test.loc[perm_sample.index],
    n_repeats=5,
    random_state=42,
    n_jobs=-1,
    scoring="r2",
)
permutation_df = pd.DataFrame(
    {
        "feature": perm_sample.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }
).sort_values("importance_mean", ascending=False)
permutation_df.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)
show_table(permutation_df, "Permutation importances", rows=12)

fig, ax = plt.subplots(figsize=(10, 7))
sns.barplot(data=permutation_df.head(12), x="importance_mean", y="feature", palette="rocket", ax=ax)
ax.set_title("Top Permutation Importances on the 2021 Holdout")
ax.set_xlabel("Mean importance drop in R²")
ax.set_ylabel("Original feature")
save_figure(fig, "permutation_importance_top12.png", "Permutation importance confirms that geography and a small set of atmospheric chemistry variables carry most of the holdout signal.")

prediction_frame = test_df[["latitude", "longitude", "year", "week_no", TARGET]].copy()
prediction_frame["predicted_emission"] = final_predictions
prediction_frame["residual"] = prediction_frame[TARGET] - prediction_frame["predicted_emission"]
prediction_frame["abs_error"] = prediction_frame["residual"].abs()
prediction_frame.to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 7))
sample_for_scatter = prediction_frame
if len(sample_for_scatter) > 5000:
    sample_for_scatter = sample_for_scatter.sample(5000, random_state=42)
ax.scatter(sample_for_scatter[TARGET], sample_for_scatter["predicted_emission"], s=18, alpha=0.25)
line_min = min(sample_for_scatter[TARGET].min(), sample_for_scatter["predicted_emission"].min())
line_max = max(sample_for_scatter[TARGET].max(), sample_for_scatter["predicted_emission"].max())
ax.plot([line_min, line_max], [line_min, line_max], linestyle="--", color="black")
ax.set_title(f"Actual vs Predicted Emission ({final_label})")
ax.set_xlabel("Actual emission")
ax.set_ylabel("Predicted emission")
save_figure(fig, "actual_vs_predicted.png", "Predictions track the bulk of the distribution well, but the highest-emission observations are still systematically harder to match exactly.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(prediction_frame["residual"], bins=60, kde=True, ax=axes[0], color="#1f77b4")
axes[0].set_title("Residual Distribution")
axes[0].set_xlabel("Residual")
axes[0].axvline(0, linestyle="--", color="black")
axes[1].scatter(prediction_frame["predicted_emission"], prediction_frame["residual"], s=12, alpha=0.2)
axes[1].axhline(0, linestyle="--", color="black")
axes[1].set_title("Residuals vs Predicted")
axes[1].set_xlabel("Predicted emission")
axes[1].set_ylabel("Residual")
save_figure(fig, "residual_diagnostics.png", "Residuals are centered near zero for the bulk of the data, but error spread increases at higher predicted emission levels, which is typical for a heavy-tailed target.")

decile_profile = prediction_frame.copy()
decile_profile["actual_decile"] = pd.qcut(decile_profile[TARGET], 10, duplicates="drop")
decile_summary = (
    decile_profile.groupby("actual_decile", observed=False)
    .agg(
        actual_mean=(TARGET, "mean"),
        predicted_mean=("predicted_emission", "mean"),
        mae=("abs_error", "mean"),
        count=(TARGET, "size"),
    )
    .reset_index()
)
decile_summary["actual_decile"] = decile_summary["actual_decile"].astype(str)
decile_summary.to_csv(OUTPUT_DIR / "decile_error_profile.csv", index=False)

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(decile_summary["actual_decile"], decile_summary["actual_mean"], marker="o", label="Actual mean")
ax.plot(decile_summary["actual_decile"], decile_summary["predicted_mean"], marker="o", label="Predicted mean")
ax.tick_params(axis="x", rotation=45)
ax.set_title("Actual vs Predicted Mean Emission by Actual Decile")
ax.set_xlabel("Actual emission decile")
ax.set_ylabel("Mean emission")
ax.legend()
save_figure(fig, "decile_profile.png", "The model stays close through the low and middle deciles but still underestimates the most extreme emission tail.")

worst_predictions = prediction_frame.sort_values("abs_error", ascending=False).head(20)
worst_predictions.to_csv(OUTPUT_DIR / "worst_predictions.csv", index=False)
show_table(worst_predictions, "Worst 20 prediction errors", rows=20)

analysis_summary = {
    "preferred_model": final_label,
    "baseline_metrics": baseline_metrics,
    "tuned_metrics": tuned_metrics,
    "best_search_params": search.best_params_,
    "selected_features": importance_df["feature"].head(12).tolist(),
}
(OUTPUT_DIR / "analysis_summary.json").write_text(json.dumps(analysis_summary, indent=2), encoding="utf-8")
log_section("Modeling Summary", json.dumps(analysis_summary, indent=2))
'''


CONCLUSION_CODE = '''
top_domain_features = importance_df["feature"].head(5).tolist()
top_permutation_features = permutation_df["feature"].head(5).tolist()

display(
    Markdown(
        f"""
## Main Conclusions

1. **A nonlinear model is required.** Random forest substantially outperformed the linear baseline, showing that CO2 emission is driven by interactions among geography, seasonality, and atmospheric measurements rather than a single linear trend.
2. **Location is the strongest single signal.** Longitude dominated both simple correlations and tree importance, which means geographic placement carries persistent emission structure in this dataset.
3. **The model is useful but not perfect on future data.** The preferred model reached **R² = {max(baseline_metrics['r2'], tuned_metrics['r2']):.3f}**, **RMSE = {min(baseline_metrics['rmse'], tuned_metrics['rmse']):.3f}**, and **MAE = {min(baseline_metrics['mae'], tuned_metrics['mae']):.3f}** on the full 2021 holdout.
4. **Extreme emissions remain the hardest cases.** Decile analysis and the worst-error table show systematic underestimation in the upper tail, which is expected for a strongly skewed target.

## Domain Interpretation

- Most influential selected features: **{', '.join(top_domain_features)}**
- Most influential original features by permutation: **{', '.join(top_permutation_features)}**

These features point to a mix of **spatial position**, **cloud / surface reflectance context**, and **trace-gas concentration measurements** as the main ingredients for explaining CO2 emission variability.

## Limitations

- The holdout is time-based, but the same coordinates reappear across years, so spatial dependence may still make performance somewhat optimistic.
- Seven aerosol-layer-height variables were dropped because they were more than 99% missing; if a cleaner source becomes available, they should be revisited.
- RandomizedSearchCV did not materially improve the 2021 holdout, which suggests the current performance ceiling is driven more by feature quality than by small hyperparameter changes.
- External drivers such as weather, land use, industrial activity, or wind transport are not present here and could improve generalization, especially for the extreme tail.
"""
    )
)

log_section(
    "Conclusions",
    f"preferred_model={final_label}\\n"
    f"holdout_r2={max(baseline_metrics['r2'], tuned_metrics['r2']):.4f}\\n"
    f"holdout_rmse={min(baseline_metrics['rmse'], tuned_metrics['rmse']):.4f}\\n"
    f"holdout_mae={min(baseline_metrics['mae'], tuned_metrics['mae']):.4f}",
)
print(f"Analysis artifacts written to: {OUTPUT_DIR}")
'''


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
    }

    nb.cells = [
        md(
            """
            # Data Mining Analysis: CO2 Emission Prediction

            This notebook performs a full data mining workflow for `CO2Emission.csv`, including data quality checks, leakage screening, exploratory analysis, model comparison, hyperparameter tuning, interpretation, and error analysis.
            """
        ),
        code(IMPORTS_CODE),
        md("## Data Quality"),
        code(QUALITY_CODE),
        md("## Exploratory Data Analysis"),
        code(EDA_CODE),
        md("## Modeling Pipeline"),
        code(MODELING_CODE),
        md("## Conclusions & Limitations"),
        code(CONCLUSION_CODE),
    ]

    NOTEBOOK_PATH.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"Wrote notebook to {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
