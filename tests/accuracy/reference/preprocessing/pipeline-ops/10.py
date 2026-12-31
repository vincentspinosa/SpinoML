from sklearn.preprocessing import PowerTransformer as P; o = P(method='yeo-johnson', standardize=False).fit(df.loc[tr, ['c']]).transform(df[['c']])
out({'c': o[:,0]})
