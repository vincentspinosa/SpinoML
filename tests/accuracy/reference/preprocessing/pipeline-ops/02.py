from sklearn.preprocessing import Normalizer; o = Normalizer(norm={{v0}}).fit_transform(df[['b','c','d']])
out({"b": o[:,0], "c": o[:,1], "d": o[:,2]})
