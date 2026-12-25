from sklearn.feature_selection import mutual_info_classif as M; s = M(df.loc[tr, ['b','d','y']], df.loc[tr, 'cls'], n_neighbors=3, random_state=0)
out({'s': s})
