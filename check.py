import pickle

with open("data/GIS/Kashmir/Layouts/nodes.pkl", "rb") as f:
    obj = pickle.load(f)

print(type(obj))

if isinstance(obj, dict):
    print(list(obj.items())[:5])