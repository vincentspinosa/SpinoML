from sklearn.preprocessing import MinMaxScaler as S; t = S(feature_range=(-1, 2), clip=True).fit(df.loc[tr, ['a','c']]); o = t.transform(df[['a','c']])
