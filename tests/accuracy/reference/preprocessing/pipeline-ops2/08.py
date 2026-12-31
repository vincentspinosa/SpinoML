m = df.loc[tr].groupby('grp')['a'].mean(); o = df['a'].fillna(df['grp'].map(m))
out({'a': o})
