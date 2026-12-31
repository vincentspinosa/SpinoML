from sklearn.preprocessing import OneHotEncoder as O; t = O(min_frequency=3, handle_unknown='ignore', sparse_output=False).fit(df.loc[tr, ['cat']]); o = t.transform(df[['cat']])
out({n: o[:,j] for j, n in enumerate(t.get_feature_names_out())})
