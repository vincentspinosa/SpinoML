m = df[['a','c']].isna()
print(json.dumps({'corr': float(m.corr().iloc[0, 1]), 'both': int((m['a'] & m['c']).sum())}))
