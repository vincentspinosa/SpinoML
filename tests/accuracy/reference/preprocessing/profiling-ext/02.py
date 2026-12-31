o = []
for x, y in [("a","b"),("a","c"),("b","c")]:
    s = df[[x, y]].dropna(); r = {{fn}}(s[x], s[y]); o.append([float(r[0]), float(r[1])])
print(json.dumps(o))
