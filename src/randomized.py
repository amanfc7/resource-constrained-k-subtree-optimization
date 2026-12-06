import random
import math
import time
from rc_kst import evaluate_solution

def randomized_construct(instance, alpha=0.2, seed=None, deadline=None):
    """
    Randomized greedy construction using a Restricted Candidate List.

    alpha controls the size of the RCL:
        0.0 = choose only the best candidate
        0.2 = randomly choose among the best 20%
        1.0 = randomly choose among all candidates
    """

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")

    rng = random.Random(seed)

    n = instance.n
    k = instance.k
    m = instance.m

    # Count the candidate extensions evaluated during construction.
    evaluated_neighbors = 0

    # Build adjacency lists.
    adjacency = [[] for _ in range(n + 1)]

    for u, v, weight, consumption in instance.edges:
        adjacency[u].append((v, weight, consumption))
        adjacency[v].append((u, weight, consumption))

    # Total available node resources.
    total_resources = [
        sum(instance.node_resources[v][r] for v in range(n))
        for r in range(m)
    ]

    # Calculate the resource score of each node.
    node_scores = []

    for node in range(1, n + 1):

        if deadline is not None and time.perf_counter() >= deadline:
            return None

        score = 0.0

        for r in range(m):
            if total_resources[r] > 0:
                score += (
                    instance.node_resources[node - 1][r]
                    / total_resources[r]
                )

        node_scores.append((score, node))

    # Sort from highest resource score to lowest.
    node_scores.sort(key=lambda x: (-x[0], x[1]))

    # Randomly select the starting node from the RCL.
    rcl_size = max(1, math.ceil(alpha * len(node_scores)))
    start_candidates = node_scores[:rcl_size]
    start = rng.choice(start_candidates)[1]

    selected = {start}
    selected_edges = []
    slack = instance.node_resources[start - 1].copy()

    # Add one new node and one connecting edge at each iteration.
    while len(selected) < k:

        # Stop if the time limit has been reached.
        if deadline is not None and time.perf_counter() >= deadline:
            return None

        candidates = []

        for u in sorted(selected):

            # Check the deadline while examining candidates.
            if deadline is not None and time.perf_counter() >= deadline:
                return None

            for v, weight, consumption in adjacency[u]:

                if deadline is not None and time.perf_counter() >= deadline:
                    return None

                if v in selected:
                    continue

                evaluated_neighbors += 1

                new_slack = [
                    slack[r]
                    + instance.node_resources[v - 1][r]
                    - consumption[r]
                    for r in range(m)
                ]

                deficit = 0.0
                surplus = 0.0

                for r in range(m):
                    scale = max(1, total_resources[r])

                    if new_slack[r] < 0:
                        deficit += -new_slack[r] / scale
                    else:
                        surplus += new_slack[r] / scale

                score = (
                    deficit,
                    weight,
                    -surplus,
                    v,
                    u
                )

                candidates.append(
                    (score, u, v, new_slack)
                )

        if not candidates:
            return {
                "edges": selected_edges,
                "evaluation": evaluate_solution(instance, selected_edges),
                "evaluated_neighbors": evaluated_neighbors
            }

        # Sort candidates from best to worst.
        candidates.sort(key=lambda x: x[0])

        # Prefer candidates that preserve all resource constraints.
        feasible_candidates = [
            candidate
            for candidate in candidates
            if candidate[0][0] == 0
        ]

        if feasible_candidates:
            candidate_pool = feasible_candidates
        else:
            # If none preserve feasibility, use the least damaging candidates.
            candidate_pool = candidates

        # Select randomly from the best fraction of the candidate pool.
        rcl_size = max(
            1,
            math.ceil(alpha * len(candidate_pool))
        )

        rcl = candidate_pool[:rcl_size]

        _, u, v, new_slack = rng.choice(rcl)

        selected.add(v)
        selected_edges.append((u, v))
        slack = new_slack

    # Check the deadline before evaluating the completed solution.
    if deadline is not None and time.perf_counter() >= deadline:
        return None

    evaluation = evaluate_solution(instance, selected_edges)

    return {
        "edges": selected_edges,
        "evaluation": evaluation,
        "evaluated_neighbors": evaluated_neighbors
    }

def randomized_restarts(
    instance,
    alpha=0.2,
    attempts=100,
    seed=42,
    deadline=None
):
    start_time = time.perf_counter()

    best_solution = None
    feasible_solutions = []
    feasible_attempts = 0
    seen_solutions = set()
    completed_attempts = 0
    total_evaluated_neighbors = 0

    # Stores progress across construction attempts.
    history = []

    for attempt in range(attempts):

        # Stop starting new attempts when the deadline is reached.
        if deadline is not None and time.perf_counter() >= deadline:
            break

        result = randomized_construct(
            instance,
            alpha=alpha,
            seed=seed + attempt,
            deadline=deadline
        )

        # A None result can mean that construction timed out.
        if result is None:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            continue

        completed_attempts += 1
        total_evaluated_neighbors += result.get(
            "evaluated_neighbors", 0
        )

        evaluation = result["evaluation"]

        if not evaluation["valid"] or not evaluation["feasible"]:

            history.append({
                "iteration": attempt + 1,
                "objective": None,
                "best_objective": (
                    best_solution["evaluation"]["objective"]
                    if best_solution is not None else None
                ),
                "slack": None,
                "min_slack": None,
                "runtime": time.perf_counter() - start_time
            })

            continue

        # Count every feasible attempt, including duplicates.
        feasible_attempts += 1

        edge_set = frozenset(
            (min(u, v), max(u, v))
            for u, v in result["edges"]
        )

        # Store only unique solutions.
        if edge_set not in seen_solutions:
            seen_solutions.add(edge_set)

            solution = {
                "edges": result["edges"],
                "evaluation": evaluation,
                "edge_set": edge_set
            }

            feasible_solutions.append(solution)

        # Update the best solution even if it is a duplicate.
        if (
            best_solution is None
            or evaluation["objective"]
            < best_solution["evaluation"]["objective"]
        ):
            best_solution = {
                "edges": result["edges"],
                "evaluation": evaluation,
                "edge_set": edge_set
            }

        # Record objective and resource slack after this attempt.
        history.append({
            "iteration": attempt + 1,
            "objective": evaluation["objective"],
            "best_objective": best_solution["evaluation"]["objective"],
            "slack": evaluation["slack"].copy(),
            "min_slack": min(evaluation["slack"]),
            "runtime": time.perf_counter() - start_time
        })

    runtime = time.perf_counter() - start_time

    return {
        "best": best_solution,
        "feasible_solutions": feasible_solutions,
        "attempts": completed_attempts,
        "iterations": completed_attempts,
        "evaluated_neighbors": total_evaluated_neighbors,
        "feasible_attempts": feasible_attempts,
        "unique_feasible_solutions": len(feasible_solutions),
        "success_rate": (
            feasible_attempts / completed_attempts
            if completed_attempts > 0 else 0
        ),
        "history": history,
        "runtime": runtime
    }
