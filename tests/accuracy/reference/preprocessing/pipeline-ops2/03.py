from sklearn.preprocessing import TargetEncoder as T; m = T(target_type='continuous', smooth={{v0}}).fit(df.loc[tr, ['cat']], df.loc[tr, 'y']); o = m.transform(df[['cat']])[:,0]
out({'e': o})
