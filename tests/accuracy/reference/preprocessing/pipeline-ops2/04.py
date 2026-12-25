o = df[['t','a']].rank(method={{v0}}, pct={{v1}})
out({'t': o['t'], 'a': o['a']})
