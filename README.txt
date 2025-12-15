README.txt
================================================
Simple CMP Network, Adjacency Matrix & Graph Model
================================================

1. Purpose of this Project
-------------------------
This project builds a simple but realistic network model
for the Convoy Movement Problem (CMP).

• Cities are nodes
• Routes between cities are arcs
• Multiple arcs can exist between the same cities
  (road, rail, air)
• Each route has time, cost, and CO₂ values

This network is used as input for optimization algorithms
such as ILP, ACO, HACO, GA, and PSO.

--------------------------------------------------------

2. Graph (Machine) Representation
---------------------------------
The network is stored as a:

• Directed Multi-Graph

Meaning:

• Directed:
  Route i → j is different from j → i

• Multi-Graph:
  More than one arc can exist between the same two nodes

This is required because multiple transportation modes
exist between the same cities.

Internally, the graph is represented as:

G = (N, A)

Where:
• N = set of nodes (cities)
• A = set of directed arcs (routes)

--------------------------------------------------------

3. Nodes (Cities)
----------------
• Total nodes: 55
• Node IDs: 0 to 54
• Each node has (x, y) coordinates

File:
data/cmp_55_demo/nodes_55.csv

Format:
node, x, y

The coordinates are used ONLY for visualization.
They are not used in optimization.

--------------------------------------------------------

4. Arcs (Routes) – Machine Readable Format
------------------------------------------
Routes are stored in:

data/cmp_55_demo/edges_55_multiarc.csv

Each row represents ONE directed arc.

Format:
u, v, key, mode, distance_km, travel_time_hr, cost, co2_kg

Meaning:

• u    → start node
• v    → end node
• key  → arc index (parallel arc)
• mode → road / rail / air
• distance_km → route length
• travel_time_hr → travel time
• cost → travel cost
• co2_kg → CO₂ emission

Example:
0,10,2,road,8.58,0.14,343.3,2.14

This means:
A road route from node 0 to node 10
with its own time, cost, and emission.

Multiple rows with the same (u, v)
represent multiple transportation modes.

--------------------------------------------------------

5. Why Multi-Arcs Are Needed
----------------------------
Between two cities (i, j), different travel options exist:

• Road → slow, low cost
• Rail → medium speed and cost
• Air  → fast, high cost and emissions

So the graph allows:
(i → j, road)
(i → j, rail)
(i → j, air)

This makes the network realistic
and suitable for CMP.

--------------------------------------------------------

6. Adjacency Matrix (Connectivity Matrix)
----------------------------------------
File:
data/cmp_55_demo/adjacency_55_binary.csv

This is a SIMPLE binary matrix.

Definition:

Adj[i][j] = 1 → at least one route exists from i to j
Adj[i][j] = 0 → no route exists from i to j

Important points:

• The adjacency matrix shows ONLY connectivity
• It does NOT store:
  - travel time
  - cost
  - CO₂
  - transportation mode

Purpose of adjacency matrix:

• Quick connectivity checks
• Feasibility testing
• Graph analysis
• Algorithm initialization

--------------------------------------------------------

7. Difference Between Edge List and Adjacency Matrix
----------------------------------------------------
Edge List (edges_55_multiarc.csv):
• Stores ALL details
• Supports multiple arcs
• Used for optimization

Adjacency Matrix:
• Stores only yes/no connection
• No weights or modes
• Used for fast checks

Both representations are useful
and serve different purposes.

--------------------------------------------------------

8. GraphML File (Complete Graph Storage)
----------------------------------------
File:
data/cmp_55_demo/cmp_55_nodes_multimodal.graphml

This file stores:
• Nodes
• Multi-arcs
• All attributes

Used for:
• Visualization
• Debugging
• Graph tools (Gephi, NetworkX)

--------------------------------------------------------

9. Planner-Style Visualization
------------------------------
File:
data/cmp_55_demo/cmp_55_nodes_planner_view.png

This figure shows the same graph in layers:

• Road layer (bottom)
• Rail layer (middle)
• Air layer (top)

Each layer:
• Uses the same nodes
• Shows only its own routes

This makes multi-modal routes
easy to understand visually.

--------------------------------------------------------

10. Fundamental CMP Idea (Very Simple)
--------------------------------------
Let:

x(i,j,k) = 1 if route from i to j using mode k is chosen
x(i,j,k) = 0 otherwise

Then:

Total Time  = Σ travel_time × x
Total Cost  = Σ cost × x
Total CO₂   = Σ co2 × x

The goal is to choose routes
that minimize one or more of these values.

--------------------------------------------------------

11. Summary
-----------
• Multi-modal CMP network
• Directed multi-graph
• Efficient machine-readable storage
• Clear adjacency matrix
• Ready for optimization algorithms

This project provides a clean and simple
foundation for solving CMP.
--------------------------------------------------------






--------------------------------------------------------
ACO Model first iteration -


CMP – INITIAL ACO BASELINE RECORD
================================

Model Type:
-----------
Ant Colony Optimization (ACO) – Baseline Model

Purpose:
--------
To evaluate the initial performance of an arc-level ACO model on a
multi-modal, multi-arc Convoy Movement Problem (CMP) graph without
additional constraints.

Graph Description:
------------------
- Graph Type      : Directed Multi-Graph
- Nodes           : 55
- Arcs            : Multiple arcs allowed between same node pairs
- Transport Modes : Road, Rail, Air
- Data Source     : edges_55_multiarc.csv

Objective Function (Single Objective):
--------------------------------------
Minimize total travel time of a single convoy.

Fitness Function:
-----------------
Total Travel Time = Sum of travel_time_hr over selected arcs

ACO Parameters:
---------------
- Number of Ants        : 20
- Number of Iterations : 50
- Alpha (pheromone)    : 1.0
- Beta (heuristic)     : 2.0
- Evaporation Rate     : 0.5
- Heuristic            : 1 / travel_time_hr

Experiment Setup:
-----------------
- Start Node : 0
- End Node   : 30
- Constraints:
  * No headway constraints
  * No time windows
  * No mode restrictions
  * No congestion or conflict modeling

Results:
--------
- Best Path Found:
  0 → 40 → 30

- Total Travel Time:
  0.03584 hours (~2.15 minutes)

- Convergence Behavior:
  The best solution was found in the first iteration and remained
  unchanged across all 50 iterations.

Observations:
-------------
- The model converged very quickly due to the presence of highly
  dominant air arcs with extremely low travel times.
- Air routes dominate the solution space because no penalties or
  restrictions are currently applied.
- This behavior confirms correct exploitation by ACO but also
  highlights the need for additional constraints or multi-objective
  trade-offs.

Conclusion:
-----------
The baseline ACO model is functionally correct and successfully
operates on a multi-arc CMP graph. However, the absence of constraints
leads to trivial solutions dominated by fastest transport modes.
This baseline serves as a reference point for future extensions.

Next Steps:
-----------
- Introduce multi-objective fitness (time, cost, CO₂)
- Apply penalties or limits on air routes
- Add local search (Hybrid ACO)
- Introduce CMP-specific constraints (headway, time windows)

Status:
-------
Baseline established. Ready for constrained and multi-objective modeling.
