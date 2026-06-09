import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_regression
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

DATA_PATH = '/Users/leo/Code/Local/DataMiningSkill/data-mining-CO2-workspace/CO2Emission.csv'
RESULTS_DIR = '/Users/leo/Code/Local/DataMiningSkill/results-no-skill'

# ============================================================
# 1. DATA LOADING AND OVERVIEW
# ============================================================
print("=" * 60)
print("1. DATA LOADING AND OVERVIEW")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")
print(f"Rows: {df.shape[0]:,}, Columns: {df.shape[1]}")
print(f"\nColumn types:")
print(f"  Numeric: {df.select_dtypes(include=[np.number]).shape[1]}")
print(f"  Categorical/Object: {df.select_dtypes(include=['object']).shape[1]}")

print(f"\nTarget variable 'emission' statistics:")
print(df['emission'].describe().to_string())

# Save overview figure
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].hist(df['emission'], bins=100, edgecolor='black', alpha=0.7)
axes[0].set_title('Distribution of CO2 Emission')
axes[0].set_xlabel('Emission')
axes[0].set_ylabel('Frequency')

axes[1].hist(np.log1p(df['emission']), bins=100, edgecolor='black', alpha=0.7, color='green')
axes[1].set_title('Log-transformed Emission')
axes[1].set_xlabel('log(1 + Emission)')
axes[1].set_ylabel('Frequency')

sns.boxplot(y=df['emission'], ax=axes[2])
axes[2].set_title('Emission Boxplot')
axes[2].set_ylabel('Emission')

plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/fig1_emission_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: fig1_emission_distribution.png")

# ============================================================
# 2. MISSING VALUES ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("2. MISSING VALUES ANALYSIS")
print("=" * 60)

missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing %', ascending=False)
print(f"\nColumns with missing values: {len(missing_df)}")
print(missing_df.to_string())

# Group by sensor type
sensor_groups = {
    'SulphurDioxide': [c for c in df.columns if c.startswith('SulphurDioxide')],
    'CarbonMonoxide': [c for c in df.columns if c.startswith('CarbonMonoxide')],
    'NitrogenDioxide': [c for c in df.columns if c.startswith('NitrogenDioxide')],
    'Formaldehyde': [c for c in df.columns if c.startswith('Formaldehyde')],
    'UvAerosolIndex': [c for c in df.columns if c.startswith('UvAerosolIndex')],
    'Ozone': [c for c in df.columns if c.startswith('Ozone')],
    'UvAerosolLayerHeight': [c for c in df.columns if c.startswith('UvAerosolLayerHeight')],
    'Cloud': [c for c in df.columns if c.startswith('Cloud')],
}
print("\nMissing values by sensor group:")
for sensor, cols in sensor_groups.items():
    pct = df[cols[0]].isnull().mean() * 100
    print(f"  {sensor}: {pct:.1f}% missing ({len(cols)} features)")

# Visualize missing data
fig, ax = plt.subplots(figsize=(12, 8))
missing_cols = missing_df.index.tolist()
missing_pcts = missing_df['Missing %'].values
bars = ax.barh(range(len(missing_cols)), missing_pcts, color='coral')
ax.set_yticks(range(len(missing_cols)))
ax.set_yticklabels([c[:40] for c in missing_cols], fontsize=7)
ax.set_xlabel('Missing %')
ax.set_title('Missing Values by Feature')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/fig2_missing_values.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: fig2_missing_values.png")

# ============================================================
# 3. TEMPORAL ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("3. TEMPORAL ANALYSIS")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Emission by year
yearly = df.groupby('year')['emission'].agg(['mean', 'median', 'std'])
yearly.plot(kind='bar', ax=axes[0, 0])
axes[0, 0].set_title('Average Emission by Year')
axes[0, 0].set_ylabel('Emission')
axes[0, 0].tick_params(axis='x', rotation=0)

# Weekly trend by year
for yr in df['year'].unique():
    weekly = df[df['year'] == yr].groupby('week_no')['emission'].mean()
    axes[0, 1].plot(weekly.index, weekly.values, label=str(yr))
axes[0, 1].set_title('Weekly Emission Trend by Year')
axes[0, 1].set_xlabel('Week Number')
axes[0, 1].set_ylabel('Mean Emission')
axes[0, 1].legend()

# Heatmap: week vs year
pivot = df.pivot_table(values='emission', index='week_no', columns='year', aggfunc='mean')
sns.heatmap(pivot, ax=axes[1, 0], cmap='YlOrRd', fmt='.0f')
axes[1, 0].set_title('Mean Emission Heatmap (Week x Year)')

# Distribution by year
for yr in df['year'].unique():
    axes[1, 1].hist(df[df['year'] == yr]['emission'], bins=50, alpha=0.5, label=str(yr))
axes[1, 1].set_title('Emission Distribution by Year')
axes[1, 1].set_xlabel('Emission')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/fig3_temporal_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig3_temporal_analysis.png")

print(f"\nYearly statistics:")
print(yearly.to_string())

# ANOVA test for year effect
groups = [df[df['year'] == yr]['emission'].values for yr in df['year'].unique()]
f_stat, p_val = stats.f_oneway(*groups)
print(f"\nANOVA test for year effect: F={f_stat:.2f}, p={p_val:.6f}")

# ============================================================
# 4. GEOGRAPHIC ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("4. GEOGRAPHIC ANALYSIS")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Scatter plot of locations colored by mean emission
loc_mean = df.groupby(['latitude', 'longitude'])['emission'].mean().reset_index()
scatter = axes[0].scatter(loc_mean['longitude'], loc_mean['latitude'],
                          c=loc_mean['emission'], cmap='YlOrRd', s=15, alpha=0.7)
plt.colorbar(scatter, ax=axes[0])
axes[0].set_title('Mean CO2 Emission by Location')
axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')

# Top 10 locations by emission
top_locs = loc_mean.nlargest(10, 'emission')
axes[1].barh(range(len(top_locs)),
             top_locs['emission'].values,
             tick_label=[f"({r['latitude']:.1f}, {r['longitude']:.1f})" for _, r in top_locs.iterrows()])
axes[1].set_title('Top 10 Locations by Mean Emission')
axes[1].set_xlabel('Mean Emission')

# Histogram of mean emissions per location
axes[2].hist(loc_mean['emission'], bins=50, edgecolor='black', alpha=0.7, color='teal')
axes[2].set_title('Distribution of Mean Emission per Location')
axes[2].set_xlabel('Mean Emission')
axes[2].set_ylabel('Number of Locations')

plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/fig4_geographic_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig4_geographic_analysis.png")

print(f"\nNumber of unique locations: {len(loc_mean)}")
print(f"\nTop 10 highest-emission locations:")
print(top_locs[['latitude', 'longitude', 'emission']].to_string(index=False))

# ============================================================
# 5. FEATURE CORRELATION ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("5. FEATURE CORRELATION ANALYSIS")
print("=" * 60)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
corr_with_target = df[numeric_cols].corr()['emission'].drop('emission').abs().sort_values(ascending=False)

print("\nTop 15 features correlated with emission:")
print(corr_with_target.head(15).to_string())

# Correlation heatmap of top features
top_features = corr_with_target.head(20).index.tolist() + ['emission']
corr_matrix = df[top_features].corr()

fig, ax = plt.subplots(figsize=(14, 12))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, ax=ax, square=True, linewidths=0.5,
            annot_kws={'size': 7})
ax.set_title('Correlation Heatmap: Top 20 Features + Emission')
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/fig5_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: fig5_correlation_heatmap.png")

# Inter-feature correlations (highly correlated pairs)
print("\nHighly correlated feature pairs (|r| > 0.9):")
feature_cols = [c for c in numeric_cols if c != 'emission']
corr_all = df[feature_cols].corr()
high_corr_pairs = []
for i in range(len(feature_cols)):
    for j in range(i+1, len(feature_cols)):
        if abs(corr_all.iloc[i, j]) > 0.9:
            high_corr_pairs.append((feature_cols[i], feature_cols[j], corr_all.iloc[i, j]))
high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
for f1, f2, r in high_corr_pairs[:20]:
    print(f"  {f1[:45]} <-> {f2[:45]}: r={r:.3f}")
print(f"  ... Total: {len(high_corr_pairs)} pairs with |r| > 0.9")

# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 60)
print("6. FEATURE ENGINEERING AND PREPARATION")
print("=" * 60)

# Drop ID column
df_fe = df.drop(columns=['ID_LAT_LON_YEAR_WEEK'])

# Create new features
df_fe['month'] = ((df_fe['week_no'] - 1) // 4.33).astype(int) + 1
df_fe['month'] = df_fe['month'].clip(1, 12)
df_fe['is_holiday_season'] = df_fe['week_no'].isin([1, 2, 51, 52]).astype(int)
df_fe['lat_lon_interaction'] = df_fe['latitude'] * df_fe['longitude']

# Aggregate features per sensor group (statistical summaries)
for sensor, cols in sensor_groups.items():
    valid_cols = [c for c in cols if c in df_fe.columns]
    if valid_cols:
        df_fe[f'{sensor}_mean'] = df_fe[valid_cols].mean(axis=1)
        df_fe[f'{sensor}_std'] = df_fe[valid_cols].std(axis=1)
        df_fe[f'{sensor}_missing_count'] = df_fe[valid_cols].isnull().sum(axis=1)

print(f"Shape after feature engineering: {df_fe.shape}")
print(f"New features added: month, is_holiday_season, lat_lon_interaction, sensor aggregates")

# ============================================================
# 7. DATA PREPROCESSING
# ============================================================
print("\n" + "=" * 60)
print("7. DATA PREPROCESSING")
print("=" * 60)

# Separate target
y = df_fe['emission']
X = df_fe.drop(columns=['emission'])

# Drop columns with > 90% missing
high_missing = X.columns[X.isnull().mean() > 0.9].tolist()
print(f"Dropping {len(high_missing)} columns with > 90% missing: {high_missing}")
X = X.drop(columns=high_missing)

# Impute remaining missing values
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
print(f"Imputed missing values with median strategy")

print(f"Final feature matrix shape: {X_imputed.shape}")

# ============================================================
# 8. MODEL TRAINING AND EVALUATION
# ============================================================
print("\n" + "=" * 60)
print("8. MODEL TRAINING AND EVALUATION")
print("=" * 60)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)
print(f"Train size: {X_train.shape[0]:,}, Test size: {X_test.shape[0]:,}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=0.1, max_iter=5000),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42),
}

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    if 'Linear' in name or 'Ridge' in name or 'Lasso' in name:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'predictions': y_pred}
    print(f"  RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

# Results summary table
results_df = pd.DataFrame({k: {'RMSE': v['RMSE'], 'MAE': v['MAE'], 'R2': v['R2']}
                           for k, v in results.items()}).T
results_df = results_df.sort_values('RMSE')
print("\n" + "=" * 50)
print("MODEL COMPARISON SUMMARY")
print("=" * 50)
print(results_df.to_string())

# Best model
best_model_name = results_df.index[0]
print(f"\nBest model: {best_model_name}")
print(f"  RMSE: {results_df.loc[best_model_name, 'RMSE']:.4f}")
print(f"  MAE: {results_df.loc[best_model_name, 'MAE']:.4f}")
print(f"  R2: {results_df.loc[best_model_name, 'R2']:.4f}")

# Visualize model comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

metrics = ['RMSE', 'MAE', 'R2']
for i, metric in enumerate(metrics):
    vals = results_df[metric]
    if metric == 'R2':
        colors = ['green' if v == vals.max() else 'steelblue' for v in vals]
    else:
        colors = ['green' if v == vals.min() else 'steelblue' for v in vals]
    axes[i].barh(results_df.index, vals, color=colors)
    axes[i].set_title(metric)
    axes[i].tick_params(axis='y', labelsize=8)

plt.suptitle('Model Performance Comparison', fontsize=14)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/fig6_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: fig6_model_comparison.png")

# ============================================================
# 9. BEST MODEL DEEP DIVE
# ============================================================
print("\n" + "=" * 60)
print("9. BEST MODEL ANALYSIS")
print("=" * 60)

best_pred = results[best_model_name]['predictions']
residuals = y_test - best_pred

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Actual vs Predicted
axes[0, 0].scatter(y_test, best_pred, alpha=0.3, s=5)
max_val = max(y_test.max(), best_pred.max())
axes[0, 0].plot([0, max_val], [0, max_val], 'r--', linewidth=2)
axes[0, 0].set_xlabel('Actual')
axes[0, 0].set_ylabel('Predicted')
axes[0, 0].set_title(f'{best_model_name}: Actual vs Predicted')

# Residuals distribution
axes[0, 1].hist(residuals, bins=100, edgecolor='black', alpha=0.7)
axes[0, 1].axvline(0, color='red', linestyle='--')
axes[0, 1].set_title('Residuals Distribution')
axes[0, 1].set_xlabel('Residual')

# Residuals vs Predicted
axes[1, 0].scatter(best_pred, residuals, alpha=0.3, s=5)
axes[1, 0].axhline(0, color='red', linestyle='--')
axes[1, 0].set_xlabel('Predicted')
axes[1, 0].set_ylabel('Residual')
axes[1, 0].set_title('Residuals vs Predicted')

# Q-Q plot
stats.probplot(residuals, dist="norm", plot=axes[1, 1])
axes[1, 1].set_title('Q-Q Plot of Residuals')

plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/fig7_best_model_diagnostics.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig7_best_model_diagnostics.png")

# Feature importance (for tree-based models)
if best_model_name in ['Random Forest', 'Gradient Boosting']:
    best_model_obj = models[best_model_name]
    importances = best_model_obj.feature_importances_
    feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 12))
    feat_imp.head(25).plot(kind='barh', ax=ax)
    ax.set_title(f'Top 25 Feature Importances ({best_model_name})')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig8_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: fig8_feature_importance.png")

    print(f"\nTop 20 most important features ({best_model_name}):")
    print(feat_imp.head(20).to_string())
else:
    # Use Random Forest for feature importance regardless
    rf = models['Random Forest']
    importances = rf.feature_importances_
    feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 12))
    feat_imp.head(25).plot(kind='barh', ax=ax, color='teal')
    ax.set_title('Top 25 Feature Importances (Random Forest)')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig8_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: fig8_feature_importance.png")

    print(f"\nTop 20 most important features (Random Forest):")
    print(feat_imp.head(20).to_string())

# ============================================================
# 10. FEATURE IMPORTANCE BY SENSOR GROUP
# ============================================================
print("\n" + "=" * 60)
print("10. FEATURE IMPORTANCE BY SENSOR GROUP")
print("=" * 60)

rf = models['Random Forest']
importances = rf.feature_importances_
feat_imp = pd.Series(importances, index=X_train.columns)

sensor_importance = {}
for sensor in sensor_groups.keys():
    sensor_cols = [c for c in X_train.columns if c.startswith(sensor)]
    if sensor_cols:
        sensor_importance[sensor] = feat_imp[sensor_cols].sum()

sensor_imp_series = pd.Series(sensor_importance).sort_values(ascending=False)
print("\nFeature importance by sensor group (Random Forest):")
print(sensor_imp_series.to_string())

fig, ax = plt.subplots(figsize=(10, 6))
sensor_imp_series.plot(kind='bar', ax=ax, color='coral')
ax.set_title('Total Feature Importance by Sensor Group')
ax.set_ylabel('Total Importance')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/fig9_sensor_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: fig9_sensor_importance.png")

# ============================================================
# 11. STATISTICAL TESTS
# ============================================================
print("\n" + "=" * 60)
print("11. STATISTICAL TESTS")
print("=" * 60)

# Test if emission distributions differ significantly by year
for y1, y2 in [(2019, 2020), (2020, 2021), (2019, 2021)]:
    stat, p = stats.mannwhitneyu(
        df[df['year'] == y1]['emission'],
        df[df['year'] == y2]['emission'],
        alternative='two-sided'
    )
    print(f"Mann-Whitney U test ({y1} vs {y2}): U={stat:.0f}, p={p:.6f} {'*' if p < 0.05 else 'ns'}")

# Shapiro-Wilk test on a sample (full data too large)
sample = df['emission'].sample(5000, random_state=42)
stat, p = stats.shapiro(sample)
print(f"\nShapiro-Wilk normality test on emission (n=5000): W={stat:.4f}, p={p:.6f}")
print(f"  -> Emission is {'not ' if p < 0.05 else ''}normally distributed")

# Kruskal-Wallis test by location group (high vs low emission)
loc_med = df.groupby(['latitude', 'longitude'])['emission'].median()
median_cutoff = loc_med.median()
high_locs = loc_med[loc_med > median_cutoff].index
low_locs = loc_med[loc_med <= median_cutoff].index
high_emissions = df[df.set_index(['latitude', 'longitude']).index.isin(high_locs)]['emission']
low_emissions = df[df.set_index(['latitude', 'longitude']).index.isin(low_locs)]['emission']
stat, p = stats.kruskal(high_emissions, low_emissions)
print(f"\nKruskal-Wallis test (high vs low emission locations): H={stat:.2f}, p={p:.6f}")

# ============================================================
# 12. CROSS-VALIDATION
# ============================================================
print("\n" + "=" * 60)
print("12. CROSS-VALIDATION (5-FOLD)")
print("=" * 60)

# Use a smaller subset for CV of tree models to save time
cv_sample = X_imputed.sample(10000, random_state=42)
cv_y = y.loc[cv_sample.index]

for name in ['Linear Regression', 'Ridge Regression', 'Random Forest']:
    if name == 'Linear Regression':
        model = LinearRegression()
        cv_data = StandardScaler().fit_transform(cv_sample)
    elif name == 'Ridge Regression':
        model = Ridge(alpha=1.0)
        cv_data = StandardScaler().fit_transform(cv_sample)
    else:
        model = RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)
        cv_data = cv_sample

    scores = cross_val_score(model, cv_data, cv_y, cv=5, scoring='neg_root_mean_squared_error')
    print(f"{name}: CV RMSE = {-scores.mean():.4f} (+/- {scores.std():.4f})")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
