a = df['a'].dropna()
print(json.dumps({'skew': f(a.skew()), 'kurt': f(a.kurt()), 'nu': int(a.nunique()), 'mode': f(a.mode().iloc[0]), 'modec': int((a == a.mode().iloc[0]).sum()), 'cv': f(a.std() / a.mean()), 'z': int((a == 0).sum()), 'zf': f((a == 0).mean())}))
