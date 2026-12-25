from sklearn.feature_selection import mutual_info_regression as M; s = M(df.loc[tr, ['b','d']], df.loc[tr, 'y'], n_neighbors=3, random_state=0)
out({'s': s})
