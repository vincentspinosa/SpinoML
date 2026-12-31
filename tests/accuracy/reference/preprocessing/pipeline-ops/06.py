from sklearn.preprocessing import RobustScaler as S; t = S(quantile_range=(10, 90)).fit(df.loc[tr, ['a','c']]); o = t.transform(df[['a','c']])
