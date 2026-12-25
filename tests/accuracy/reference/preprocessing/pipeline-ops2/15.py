a = df[['b','d']].to_numpy(); b = df[['y','t']].to_numpy()
out({'c': (a*b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))})
