X = df[['a','c','d']]
out({'sum': X.sum(axis=1, min_count=1), 'mean': X.mean(axis=1), 'std': X.std(axis=1), 'min': X.min(axis=1), 'max': X.max(axis=1), 'count': X.count(axis=1)})
