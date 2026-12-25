from sklearn.preprocessing import MaxAbsScaler as S; t = S().fit(df.loc[tr, ['a','c']]); o = t.transform(df[['a','c']])
