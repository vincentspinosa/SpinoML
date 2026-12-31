from sklearn.preprocessing import KBinsDiscretizer as K; o = K(n_bins=4, strategy='quantile', encode='onehot-dense', subsample=None).fit(df.loc[tr, ['c']]).transform(df[['c']])
out({f'b{j}': o[:,j] for j in range(o.shape[1])})
