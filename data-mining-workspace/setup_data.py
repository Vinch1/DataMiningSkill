from sklearn.datasets import fetch_california_housing
h = fetch_california_housing(as_frame=True)
h.frame.to_csv('data-mining-workspace/california_housing.csv', index=False)
print('Housing dataset:', h.frame.shape)
