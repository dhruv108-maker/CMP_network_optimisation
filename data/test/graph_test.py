import pandas as pd

df = pd.read_csv("data/GIS/Guj-Ahm/Layouts/edges.csv")

print(df.head(30)[["u","v"]])


out_degree = df.groupby("u").size()

print(out_degree.describe())
print("Max degree:", out_degree.max())


print(df.sample(20)[["u","v"]])


