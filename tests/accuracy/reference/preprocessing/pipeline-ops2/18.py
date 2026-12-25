out({'h': (df['when'] - pd.Timestamp('2020-02-29')).dt.total_seconds() / 3600})
