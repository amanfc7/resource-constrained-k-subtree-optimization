# Resource-Constrained k-Subtree Optimization

A Python implementation and experimental evaluation of heuristic optimization techniques for the **Resource-Constrained k-Subtree Problem (RC-k-ST)**.

The project explores deterministic and randomized construction methods, neighborhood-based search, and metaheuristic approaches to finding feasible, high-quality solutions to a graph optimization problem under resource constraints.

## Overview

The Resource-Constrained k-Subtree Problem involves selecting a subtree while satisfying resource constraints and optimizing an objective function.

This project implements and compares several heuristic optimization strategies, with an emphasis on solution quality, feasibility, computational efficiency, and search behavior.

A key implementation feature is **incremental evaluation (delta evaluation)**, which updates objective values and resource slacks based on changes to the current solution rather than recomputing all values from scratch.

## Implemented Algorithms

The project includes the following methods:

### Construction Methods
- Deterministic construction
- Randomized construction

### Search and Optimization Methods
- Beam Search
- Local Search
  - One-edge exchange
  - Two-edge exchange
  - One-node exchange
- First-improvement and best-improvement strategies
- Variable Neighborhood Descent (VND)
- Greedy Randomized Adaptive Search Procedure (GRASP)
- Simulated Annealing

## Implementation Highlights

- **Modular architecture:** Separate Python modules for construction methods, search strategies, and optimization algorithms.
- **Incremental evaluation:** Delta calculations update objective values and resource constraints for modified edges and vertices.
- **Neighborhood exploration:** Multiple exchange operators provide different ways to explore the solution space.
- **Parameter experimentation:** Different algorithm configurations and parameter settings are evaluated and compared.
- **Performance analysis:** Solution feasibility, objective values, runtime, iteration counts, neighborhood evaluations, and resource slack are recorded.

## Experimental Evaluation

The algorithms were evaluated on a collection of training and test instances covering eight graph sizes:

`50, 100, 200, 500, 1,000, 2,000, 5,000, 10,000` vertices.

| Evaluation stage | Instances |
|---|---:|
| Parameter tuning | 48 |
| Final testing | 48 |
| **Total** | **96** |

The final test experiments recorded 539 algorithm-run results, of which 371 produced feasible solutions.

The evaluation focused on:

- Feasibility under resource constraints
- Objective value and solution quality
- Runtime and search effort
- Neighborhood exploration
- Resource slack
- Effects of algorithm and parameter choices

The project also included an additional competition-instance evaluation. Feasible solutions were obtained for two of the three competition instances.

## Project Structure

The implementation is organized into separate modules:

```text
.
├── main.py
├── rc_kst.py
├── deterministic.py
├── randomized.py
├── beam_search.py
├── local_search.py
├── vnd.py
├── grasp.py
└── simulated_annealing.py
```

## Technologies

- **Language:** Python
- **Core concepts:** Graph algorithms, combinatorial optimization, heuristic search, metaheuristics
- **Methods:** Beam Search, Local Search, VND, GRASP, Simulated Annealing

## Key Takeaways

This project provided practical experience in:

- Designing and implementing optimization algorithms.
- Structuring a multi-module Python codebase.
- Developing incremental evaluation methods.
- Exploring graph neighborhoods and search strategies.
- Experimentally comparing algorithm configurations and performance.

## Notes

The implemented methods are heuristic approaches. Their results are evaluated empirically; they do not guarantee globally optimal solutions.

