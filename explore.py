import pandas as pd
df = pd.read_csv('/Users/leo/Code/Local/DataMiningSkill/data-mining-CO2-workspace/CO2Emission.csv')
print('Shape:', df.shape)
for c in df.columns:
    n = df[c].isnull().sum()
    print(f'{c}: dtype={df[c].dtype} nulls={n} ({100*n/len(df):.1f}%) nunique={df[c].nunique()}')
