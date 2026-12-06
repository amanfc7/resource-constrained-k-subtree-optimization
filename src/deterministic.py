
from rc_kst import evaluate_solution
import time

def deterministic_construct(instance, deadline=None):
    """
    Deterministic greedy construction for RC-k-ST.

    Returns:
        A dictionary containing the constructed solution and
        its evaluation, or None if a tree cannot be constructed
        or the time limit is reached.
    """

    n = instance.n
    k = instance.k
    m = instance.m

    # Build adjacency lists.
    adjacency = [[] for _ in range(n + 1)]

    for u, v, weight, consumption in instance.edges:

        if deadline is not None and time.perf_counter() >= deadline:
            return None

        adjacency[u].append((v, weight, consumption))
        adjacency[v].append((u, weight, consumption))

    # Calculate total available node resources for normalization.
    total_resources = [0] * m

    for v in range(n):

        if deadline is not None and time.perf_counter() >= deadline:
            return None

        for r in range(m):
            total_resources[r] += instance.node_resources[v][r]

    # Select the starting node with the largest normalized
    # resource supply. Ties are resolved by smaller node ID.
    def node_score(node):
        score = 0.0

        for r in range(m):

            if total_resources[r] > 0:
                score += (
                    instance.node_resources[node - 1][r]
                    / total_resources[r]
                )

        return score

    best_start = None
    best_start_score = None

    for node in range(1, n + 1):

        if deadline is not None and time.perf_counter() >= deadline:
            return None

        candidate_start_score = (node_score(node), -node)

        if (
            best_start_score is None
            or candidate_start_score > best_start_score
        ):
            best_start_score = candidate_start_score
            best_start = node

    start = best_start

    selected = {start}
    selected_edges = []

    # Current resource balance:
    # node resources minus edge resource consumption.
    slack = instance.node_resources[start - 1].copy()

    # Grow the tree until exactly k nodes are selected.
    while len(selected) < k:

        if deadline is not None and time.perf_counter() >= deadline:
            return None

        best_candidate = None
        best_score = None

        # Consider every edge connecting the current tree
        # to a node outside the current tree.
        for u in sorted(selected):

            if deadline is not None and time.perf_counter() >= deadline:
                return None

            for v, weight, consumption in adjacency[u]:

                if deadline is not None and time.perf_counter() >= deadline:
                    return None

                if v in selected:
                    continue

                new_slack = [
                    slack[r]
                    + instance.node_resources[v - 1][r]
                    - consumption[r]
                    for r in range(m)
                ]

                # Normalized resource deficit.
                deficit = 0.0
                surplus = 0.0

                for r in range(m):
                    scale = max(1, total_resources[r])

                    if new_slack[r] < 0:
                        deficit += -new_slack[r] / scale
                    else:
                        surplus += new_slack[r] / scale

                # Prefer lower deficit, then lower edge weight,
                # then greater surplus. Remaining ties are
                # resolved by node and parent IDs.
                candidate_score = (
                    deficit,
                    weight,
                    -surplus,
                    v,
                    u
                )

                if (
                    best_score is None
                    or candidate_score < best_score
                ):
                    best_score = candidate_score
                    best_candidate = (
                        u, v, weight, new_slack
                    )

        # No edge can extend the current tree.
        if best_candidate is None:
            return None

        u, v, weight, new_slack = best_candidate

        selected.add(v)
        selected_edges.append((u, v))
        slack = new_slack

    # Check the deadline before verifying the completed solution.
    if deadline is not None and time.perf_counter() >= deadline:
        return None

    # Verify the completed solution.
    evaluation = evaluate_solution(instance, selected_edges)

    return {
        "edges": selected_edges,
        "evaluation": evaluation
    }
