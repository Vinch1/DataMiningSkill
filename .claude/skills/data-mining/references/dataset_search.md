# Dataset Search Guide

When the user doesn't have data, help them find a suitable dataset. Here are the main strategies:

## Direct download sources

These sources can be fetched programmatically without API keys:

### UCI Machine Learning Repository
- URL pattern: `https://archive.ics.uci.edu/ml/machine-learning-databases/{dataset_id}/`
- The repository has a searchable index at `https://archive.ics.uci.edu/datasets`
- Many classic datasets: Iris, Wine, Adult/Census, Heart Disease, Boston Housing (deprecated — use California Housing from sklearn instead)
- Files are typically `.data` (CSV-like) or `.csv`

### Kaggle (via kagglehub)
- Install: `pip install kagglehub`
- Usage: `kagglehub.dataset_download("username/dataset-name")`
- Requires Kaggle API credentials (`~/.kaggle/kaggle.json`)
- If credentials aren't set up, guide the user to https://www.kaggle.com/docs/api

### HuggingFace Datasets
- Install: `pip install datasets`
- Usage: `datasets.load_dataset("dataset_name")`
- Many tabular datasets available
- Good for NLP-adjacent tasks too

### Government data portals
- data.gov, data.gov.uk, eurostat — these have CSV/Excel downloads
- Often require manual download, but some have APIs

### sklearn built-in datasets
- For quick demos: `sklearn.datasets.fetch_california_housing()`, `sklearn.datasets.load_wine()`, etc.
- Good for testing the workflow, but limited in variety

## Search strategy

1. Ask the user what domain interests them and what kind of problem (predict a number? classify categories? find groups?)
2. Suggest 2-3 specific datasets that match, with brief descriptions and size
3. Let the user pick
4. Download and load into a DataFrame
5. Show `.head()`, `.shape`, and `.dtypes` so the user can confirm

## Loading code pattern

```python
import pandas as pd

# From URL
df = pd.read_csv("https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
                  header=None, names=["sepal_length", "sepal_width", "petal_length", "petal_width", "class"])

# From local file
df = pd.read_csv("path/to/file.csv")

# From Excel
df = pd.read_excel("path/to/file.xlsx", sheet_name=0)

# From sklearn
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing(as_frame=True)
df = housing.frame
```

## Quick dataset recommendations by domain

| Domain | Dataset | Source | Size | Task |
|--------|---------|--------|------|------|
| Housing | California Housing | sklearn | ~20K rows | Regression |
| Health | Heart Disease | UCI | ~300 rows | Classification |
| Finance | Loan Approval | Kaggle | varies | Classification |
| Marketing | Customer Segmentation | Kaggle | varies | Clustering |
| Retail | Online Retail | UCI | ~540K rows | Association/Clustering |
| Demographics | Adult/Census Income | UCI | ~48K rows | Classification |
| Wine | Wine Quality | UCI | ~6.5K rows | Classification/Regression |
| Telecom | Telco Customer Churn | Kaggle | ~7K rows | Classification |
