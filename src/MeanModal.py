import pandas as pd 

# Index(['u', 'v', 'key', 'mode', 'distance_km', 'travel_time_hr', 'cost',
#        'co2_kg'],
#       dtype='object')

EDGE_FILE = "data/cmp_55_demo/edges_55_multiarc.csv"

df = pd.read_csv(EDGE_FILE)

SumDuration = df['travel_time_hr'].sum()
SumCost = df['cost'].sum()
SumEmmision = df['co2_kg'].sum()

print("Total Travel Time (hr): ", SumDuration)
print("Total Cost ($): ", SumCost)
print("Total CO2 Emissions (kg): ", SumEmmision)

MeanDuration = df['travel_time_hr'].mean()
MeanCost = df['cost'].mean()
MeanEmmision = df['co2_kg'].mean()

print("Mean Travel Time (hr): ", MeanDuration)
print("Mean Cost ($): ", MeanCost)
print("CO2 Emmisions", MeanEmmision)

print(df['mode'].unique())

CostMeans = df.groupby('mode')['cost'].mean()
DurationMeans = df.groupby('mode')['travel_time_hr'].mean()
EmmisionMeans = df.groupby('mode')['co2_kg'].mean()

TotalDuration = df.groupby('mode')['travel_time_hr'].sum() 
TotalCost = df.groupby('mode')['cost'].sum()
TotalEmmision = df.groupby('mode')['co2_kg'].sum()

print("Total Durations by mode:")
print("", TotalDuration)
print("", TotalCost)
print("", TotalEmmision)

print("Mean Costs by mode:")
print("", CostMeans)

print("Mean Emmisions by mode:")
print("", EmmisionMeans) 

print("Mean Durations by mode:")
print("", DurationMeans)

print('Total number of arcs:', len(df) - 1)

