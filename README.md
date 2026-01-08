# Complete Coverage Path Planning using Ant Colony Optimization (ACO)

## Overview
This project presents a complete coverage path planning (CPP) framework for a single mobile robot operating in a known, static 2D environment with obstacles. The goal is to generate a continuous, collision-free trajectory that covers 100% of the free space while minimizing path overlap and unnecessary turns.

The proposed approach combines exact space decomposition methods with Ant Colony Optimization (ACO) to optimize the global visiting order of coverage regions.

---

## Methodology

### 1. Workspace Decomposition
The free space is decomposed into obstacle-free subregions to simplify local coverage:
- **Largest Empty Rectangle (LER):** Iteratively extracts the largest free rectangular areas, enabling efficient zig-zag coverage with fewer turns.
- **Boustrophedon Cellular Decomposition (BCD):** Decomposes space based on connectivity changes during sweeping, producing fewer cells in environments with complex or concave obstacles.

---

### 2. Local Coverage Strategy
Each subregion is covered independently using a back-and-forth (lawn-mower) motion:
- Ensures full coverage of each cell
- Maintains path continuity
- Reduces local path overlap

---

### 3. Global Cell Visiting Order (TSP Formulation)
After decomposition, each subregion is modeled as a node in a graph. Determining the visiting order is formulated as a Traveling Salesman Problem (TSP), solved using **Ant Colony Optimization (ACO / ACS)** to obtain a near-optimal global sequence.

---

### 4. Handling Sparse Adjacency Graphs
Since the adjacency graph between cells is often sparse, two strategies are implemented:
- **Artificial Edge Construction:** Adds virtual edges to form a complete graph, where edge weights correspond to shortest-path distances computed on the original map.
- **Multi-Tour Strategy:** Prioritizes local cycles among adjacent regions and incrementally expands to global coverage, reducing computation time.

---

### 5. Inter-Cell Path Planning
The shortest collision-free path between consecutive regions is computed using **Dijkstra’s algorithm**, connecting the exit point of the current region to the optimal corner of the next region.

---

## Experimental Setup
- Tested on multiple grid maps with varying sizes and obstacle configurations
- Each scenario executed 20 times
- ACO parameters follow Dorigo (1997)

### Evaluation Metrics
- Coverage rate
- Path overlap ratio
- Number of turns (90° and 180°)
- Computation time

---

## Results
- **Coverage rate:** 100% in all test cases
- **Path overlap:** approximately 2% – 15%
- **LER vs. BCD:**  
  - BCD achieves lower overlap in complex environments  
  - LER produces fewer turns due to flexible sweeping directions
- **Artificial edges vs. multi-tour:**  
  - Artificial edges yield better global ordering but higher computation cost  
  - Multi-tour runs faster but may increase overlap in isolated regions


