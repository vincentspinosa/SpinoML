b = df['b']
print(json.dumps([float(st.shapiro(b)[1]), float(st.normaltest(b)[1]), float(st.jarque_bera(b)[1])]))
