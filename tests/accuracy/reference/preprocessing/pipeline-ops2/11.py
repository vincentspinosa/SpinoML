from sklearn.feature_selection import chi2; s, p = chi2(df.loc[tr, ['d','t']], df.loc[tr, 'cls'])
out({'s': s, 'p': p})
