print(json.dumps(np.exp(forward(d["p"], d["w"], [1], d["X"])[:, 0]).tolist()))
