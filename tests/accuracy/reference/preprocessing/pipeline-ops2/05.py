o = df['c'].rolling(5, min_periods=2).{{stat}}()
out({'r': o})
