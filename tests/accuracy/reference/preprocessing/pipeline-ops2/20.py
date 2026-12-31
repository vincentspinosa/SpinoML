out({'m': df['grp'].map(df.loc[tr].groupby('grp')['b'].median())})
