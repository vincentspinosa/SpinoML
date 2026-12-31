from sklearn.preprocessing import OrdinalEncoder as O; o = O(handle_unknown='use_encoded_value', unknown_value=np.nan).fit(df.loc[tr, ['cat']]).transform(df[['cat']])
out({'cat': o[:,0]})
