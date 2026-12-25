
xs = np.array(d["xs"])
print(json.dumps({"erf": erf(np.array(d["ex"])).tolist(), "acts": [act(k, xs).tolist() for k in range(6, 14)]}))
