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
