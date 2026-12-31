c = df['cat'].value_counts()
print(json.dumps([float(st.entropy(c)), float(st.entropy(c) / np.log(len(c))), float(c.max() / c.min()), float(c.max() / c.sum())]))
