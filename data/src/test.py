# import pandas as pd 


# EDGE_FILE = "data/cmp_55/edges_55_multiarc.csv"

# df = pd.read_csv(EDGE_FILE)

# print(df['travel_time_hr'].mean())


# import matplotlib.pyplot as plt

# # Fitness values extracted per iteration
# fitness = [
#     13.7147, 13.7147, 13.7147,
#     13.5722, 13.5722, 13.5722, 13.5722, 13.5722, 13.5722,
#     13.5722, 13.5722, 13.5722, 13.5722,
#     12.9745, 12.9745, 12.9745, 12.9745, 12.9745, 12.9745,
#     12.9745, 12.9745, 12.9745, 12.9745, 12.9745, 12.9745,
#     12.9745, 12.9745, 12.9745, 12.9745, 12.9745, 12.9745,
#     12.9745, 12.9745, 12.9745, 12.9745, 12.9745, 12.9745,
#     12.9745, 12.9745, 12.9745, 12.9745, 12.9745, 12.9745,
#     12.9745, 12.9745, 12.9745, 12.9745, 12.9745, 12.9745,
#     12.9745, 12.9745, 12.9745, 12.9745
# ]

# iterations = list(range(1, len(fitness) + 1))

# # Plot
# plt.figure(figsize=(8, 5))
# plt.plot(iterations, fitness)
# plt.xlabel("Iteration")
# plt.ylabel("Best Fitness Value")
# plt.title("HACO Fitness Convergence Over Iterations")
# plt.grid(True)

# plt.tight_layout()
# plt.show()




import pandas as pd
import matplotlib.pyplot as plt

# Sensitivity data

# -----------------------------
# Load sensitivity data
# -----------------------------
csv_file = "haco_sensitivity_results.csv"
df = pd.read_csv(csv_file)

# Convert numeric columns (safety)
numeric_cols = ["ALPHA", "BETA", "RHO", "best_fitness"]
df[numeric_cols] = df[numeric_cols].astype(float)

# -----------------------------
# GRAPH 1: BETA vs Best Fitness
# -----------------------------
plt.figure(figsize=(8, 5))

for alpha in sorted(df["ALPHA"].unique()):
    subset = df[df["ALPHA"] == alpha]
    grouped = subset.groupby("BETA")["best_fitness"].mean()
    plt.plot(grouped.index, grouped.values, marker='o', label=f"ALPHA = {alpha}")

plt.xlabel("Heuristic Importance (BETA)")
plt.ylabel("Best Fitness")
plt.title("Sensitivity Analysis: Effect of BETA on Fitness")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# GRAPH 2: ALPHA vs Best Fitness
# -----------------------------
plt.figure(figsize=(8, 5))

for beta in sorted(df["BETA"].unique()):
    subset = df[df["BETA"] == beta]
    grouped = subset.groupby("ALPHA")["best_fitness"].mean()
    plt.plot(grouped.index, grouped.values, marker='o', label=f"BETA = {beta}")

plt.xlabel("Pheromone Importance (ALPHA)")
plt.ylabel("Best Fitness")
plt.title("Sensitivity Analysis: Effect of ALPHA on Fitness")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# GRAPH 3: RHO vs Best Fitness
# -----------------------------
plt.figure(figsize=(8, 5))

for beta in sorted(df["BETA"].unique()):
    subset = df[df["BETA"] == beta]
    grouped = subset.groupby("RHO")["best_fitness"].mean()
    plt.plot(grouped.index, grouped.values, marker='o', label=f"BETA = {beta}")

plt.xlabel("Evaporation Rate (RHO)")
plt.ylabel("Best Fitness")
plt.title("Sensitivity Analysis: Effect of RHO on Fitness")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# GRAPH 4: Heatmap (ALPHA vs BETA)
# -----------------------------
pivot = df.pivot_table(
    index="ALPHA",
    columns="BETA",
    values="best_fitness",
    aggfunc="mean"
)

plt.figure(figsize=(7, 5))
plt.imshow(pivot, aspect="auto")
plt.colorbar(label="Best Fitness")
plt.xticks(range(len(pivot.columns)), pivot.columns)
plt.yticks(range(len(pivot.index)), pivot.index)
plt.xlabel("BETA")
plt.ylabel("ALPHA")
plt.title("Fitness Heatmap (ALPHA vs BETA)")
plt.tight_layout()
plt.show()

