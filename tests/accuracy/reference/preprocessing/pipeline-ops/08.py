from sklearn.impute import SimpleImputer as S; t = S(strategy='median', add_indicator=True).fit(df.loc[tr, ['a']]); o = t.transform(df[['a']])
out({'a': o[:,0], 'm': o[:,1]})
