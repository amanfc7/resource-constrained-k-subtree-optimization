import time
from rc_kst import evaluate_solution

def beam_search_construct(
    instance,
    beam_width=10,
    weight_factor=1.0,
    resource_penalty=1000.0,
    deadline=None
):
    """
    Beam Search construction heuristic.

    weight_factor controls the importance of objective cost.
    resource_penalty controls the penalty for negative resource slack.

    Larger beam_width keeps more partial solutions.

    deadline is an optional time limit expressed using time.perf_counter().
    """

    start_time = time.perf_counter()

    if beam_width < 1:
        raise ValueError("beam_width must be at least 1.")

    if weight_factor < 0 or resource_penalty < 0:
        raise ValueError(
            "weight_factor and resource_penalty must be nonnegative."
        )

    n = instance.n
    k = instance.k
    m = instance.m

    # Build adjacency lists.
    adjacency = [[] for _ in range(n + 1)]

    for u, v, weight, consumption in instance.edges:
        adjacency[u].append((v, weight, consumption))
        adjacency[v].append((u, weight, consumption))

    # Total available node resources, used for normalization.
    total_resources = [
        sum(instance.node_resources[v][r] for v in range(n))
        for r in range(m)
    ]

    # Estimate a scale for objective cost.
    max_edge_weight = max(
        (edge[2] for edge in instance.edges),
        default=1
    )

    weight_scale = max(1, (k - 1) * max_edge_weight)

    # Each state contains:
    # selected nodes, selected edges, resource slack, objective.
    beam = []

    # Store progress across search levels.
    history = []

    iterations = 0
    evaluated_neighbors = 0

    # Initialize with every possible starting node.
    for node in range(1, n + 1):

        if deadline is not None and time.perf_counter() >= deadline:
            return {
                "best": None,
                "history": history,
                "iterations": iterations,
                "evaluated_neighbors": evaluated_neighbors,
                "runtime": time.perf_counter() - start_time
            }

        initial_slack = tuple(instance.node_resources[node - 1])

        beam.append({
            "nodes": frozenset([node]),
            "edges": tuple(),
            "slack": initial_slack,
            "weight": 0
        })

    def score_state(state):

        # Penalize negative resource slack.
        deficit = 0.0

        for r in range(m):
            if state["slack"][r] < 0:
                deficit += (
                    -state["slack"][r]
                    / max(1, total_resources[r])
                )

        normalized_weight = state["weight"] / weight_scale

        return (
            weight_factor * normalized_weight
            + resource_penalty * deficit,
            state["weight"],
            tuple(sorted(state["nodes"]))
        )

    # Expand partial solutions until exactly k nodes are selected.
    while beam and len(beam[0]["nodes"]) < k:

        if deadline is not None and time.perf_counter() >= deadline:
            return {
                "best": None,
                "history": history,
                "iterations": iterations,
                "evaluated_neighbors": evaluated_neighbors,
                "runtime": time.perf_counter() - start_time
            }

        candidates = []
        seen_states = set()

        for state in beam:

            if deadline is not None and time.perf_counter() >= deadline:
                return {
                    "best": None,
                    "history": history,
                    "iterations": iterations,
                    "evaluated_neighbors": evaluated_neighbors,
                    "runtime": time.perf_counter() - start_time
                }

            selected = state["nodes"]

            for u in sorted(selected):

                if deadline is not None and time.perf_counter() >= deadline:
                    return {
                        "best": None,
                        "history": history,
                        "iterations": iterations,
                        "evaluated_neighbors": evaluated_neighbors,
                        "runtime": time.perf_counter() - start_time
                    }

                for v, edge_weight, consumption in adjacency[u]:

                    if deadline is not None and time.perf_counter() >= deadline:
                        return {
                            "best": None,
                            "history": history,
                            "iterations": iterations,
                            "evaluated_neighbors": evaluated_neighbors,
                            "runtime": time.perf_counter() - start_time
                        }

                    if v in selected:
                        continue

                    evaluated_neighbors += 1

                    new_nodes = selected | {v}

                    new_slack = tuple(
                        state["slack"][r]
                        + instance.node_resources[v - 1][r]
                        - consumption[r]
                        for r in range(m)
                    )

                    new_edges = state["edges"] + ((u, v),)

                    # Avoid duplicate partial states.
                    state_key = (
                        new_nodes,
                        frozenset(
                            (min(a, b), max(a, b))
                            for a, b in new_edges
                        )
                    )

                    if state_key in seen_states:
                        continue

                    seen_states.add(state_key)

                    new_state = {
                        "nodes": new_nodes,
                        "edges": new_edges,
                        "slack": new_slack,
                        "weight": state["weight"] + edge_weight
                    }

                    candidates.append(new_state)

        if not candidates:

            return {
                "best": None,
                "history": history,
                "iterations": iterations,
                "evaluated_neighbors": evaluated_neighbors,
                "runtime": time.perf_counter() - start_time
            }

        # Keep only the best beam_width partial solutions.
        candidates.sort(key=score_state)
        beam = candidates[:beam_width]

        iterations += 1

        # Record the best partial solution at this level.
        best_partial = min(
            beam,
            key=lambda state: state["weight"]
        )

        partial_slack = list(best_partial["slack"])

        history.append({
            "iteration": iterations,
            "objective": best_partial["weight"],
            "best_objective": best_partial["weight"],
            "slack": partial_slack,
            "min_slack": min(partial_slack) if partial_slack else None,
            "runtime": time.perf_counter() - start_time
        })

    # Evaluate complete solutions and select the best feasible one.
    best_solution = None

    for state in beam:

        if deadline is not None and time.perf_counter() >= deadline:
            return {
                "best": best_solution,
                "history": history,
                "iterations": iterations,
                "evaluated_neighbors": evaluated_neighbors,
                "runtime": time.perf_counter() - start_time
            }

        evaluation = evaluate_solution(
            instance,
            state["edges"]
        )

        if not evaluation["valid"] or not evaluation["feasible"]:
            continue

        if (
            best_solution is None
            or evaluation["objective"]
            < best_solution["evaluation"]["objective"]
        ):

            best_solution = {
                "edges": list(state["edges"]),
                "evaluation": evaluation
            }

    # Record the best complete feasible solution.
    if best_solution is not None:

        final_slack = best_solution["evaluation"]["slack"]

        history.append({
            "iteration": iterations,
            "objective": best_solution["evaluation"]["objective"],
            "best_objective": best_solution["evaluation"]["objective"],
            "slack": final_slack.copy(),
            "min_slack": min(final_slack) if final_slack else None,
            "runtime": time.perf_counter() - start_time
        })

    return {
        "best": best_solution,
        "history": history,
        "iterations": iterations,
        "evaluated_neighbors": evaluated_neighbors,
        "runtime": time.perf_counter() - start_time
    }
