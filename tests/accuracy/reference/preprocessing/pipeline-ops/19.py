q1, q3 = df.loc[tr, 'c'].quantile(0.25), df.loc[tr, 'c'].quantile(0.75)
out({'c': df['c'].clip(q1 - 0.5*(q3-q1), q3 + 0.5*(q3-q1))})
