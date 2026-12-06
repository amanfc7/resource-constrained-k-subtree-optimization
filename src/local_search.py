import time
from itertools import combinations, product
from rc_kst import evaluate_solution

NEIGHBORHOODS = (
    "one_edge_exchange",
    "two_edge_exchange",
    "one_node_exchange",
)

def canonical_edge(u, v):
    return min(u, v), max(u, v)

def get_edge_data(instance, edge):
    return instance.edge_lookup[canonical_edge(*edge)]

def build_tree(instance, selected_edges):
    adjacency = {node: [] for node in range(1, instance.n + 1)}
    selected_nodes = set()

    for u, v in selected_edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
        selected_nodes.update((u, v))

    return adjacency, selected_nodes

def get_components(nodes, edges):
    """Return connected components formed by the given nodes and edges."""

    adjacency = {node: [] for node in nodes}

    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)

    components = []
    visited = set()

    for start in sorted(nodes):
        if start in visited:
            continue

        component = set()
        stack = [start]
        visited.add(start)

        while stack:
            node = stack.pop()
            component.add(node)

            for neighbor in sorted(adjacency[node]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)

        components.append(component)

    return components

def calculate_move(
    instance,
    current_edges,
    current_slack,
    removed_edges,
    added_edges,
    removed_nodes=None,
    added_nodes=None,
    require_improvement=True,
    statistics_counter=None,
):
    """
    Evaluate a move using delta evaluation.
    Only changed edges and nodes update the objective and resource slack.
    statistics_counter, when supplied, counts candidate moves that
    reach the delta-evaluation stage, including rejected candidates.
    """

    if statistics_counter is not None:
        statistics_counter["evaluated_neighbors"] = (
            statistics_counter.get("evaluated_neighbors", 0) + 1
        )

    removed_nodes = removed_nodes or []
    added_nodes = added_nodes or []

    new_edge_set = {
        canonical_edge(u, v) for u, v in current_edges
    }

    delta_objective = 0
    new_slack = current_slack.copy()

    # Remove edges.
    for edge in removed_edges:
        edge = canonical_edge(*edge)

        if edge not in new_edge_set:
            return None

        new_edge_set.remove(edge)

        _, _, weight, consumption = get_edge_data(instance, edge)

        delta_objective -= weight

        for r in range(instance.m):
            new_slack[r] += consumption[r]

    # Add edges.
    for edge in added_edges:
        edge = canonical_edge(*edge)

        if edge not in instance.edge_lookup or edge in new_edge_set:
            return None

        new_edge_set.add(edge)

        _, _, weight, consumption = get_edge_data(instance, edge)

        delta_objective += weight

        for r in range(instance.m):
            new_slack[r] -= consumption[r]

    # Update node resources.
    for node in removed_nodes:
        for r in range(instance.m):
            new_slack[r] -= instance.node_resources[node - 1][r]

    for node in added_nodes:
        for r in range(instance.m):
            new_slack[r] += instance.node_resources[node - 1][r]

    # Every resulting solution must be resource-feasible.
    if any(value < 0 for value in new_slack):
        return None

    # Local Search requires improvement; SA can allow worsening moves.
    if require_improvement and delta_objective >= 0:
        return None

    return {
        "edges": sorted(new_edge_set),
        "slack": new_slack,
        "delta": delta_objective,
    }

def generate_one_edge_exchange(
    instance,
    selected_edges,
    current_slack,
    deadline=None,
    require_improvement=True,
    statistics_counter=None,
):
    """
    Remove one tree edge and replace it with an edge joining
    the two resulting components.
    """

    selected_edge_set = {
        canonical_edge(u, v) for u, v in selected_edges
    }

    selected_nodes = {
        node for edge in selected_edges for node in edge
    }

    for removed_edge in sorted(selected_edge_set):

        if deadline is not None and time.perf_counter() >= deadline:
            return

        remaining_edges = selected_edge_set - {removed_edge}

        components = get_components(
            selected_nodes,
            remaining_edges
        )

        if len(components) != 2:
            continue

        first, second = components

        for u, v, weight, consumption in instance.edges:

            if deadline is not None and time.perf_counter() >= deadline:
                return

            new_edge = canonical_edge(u, v)

            if new_edge in selected_edge_set:
                continue

            if not (
                (u in first and v in second)
                or (v in first and u in second)
            ):
                continue

            candidate = calculate_move(
                instance,
                selected_edges,
                current_slack,
                removed_edges=[removed_edge],
                added_edges=[new_edge],
                require_improvement=require_improvement,
                statistics_counter=statistics_counter,
            )

            if candidate is not None:
                yield candidate

def generate_two_edge_exchange(
    instance,
    selected_edges,
    current_slack,
    deadline=None,
    require_improvement=True,
    statistics_counter=None,
):
    """
    Remove two tree edges, creating three components.
    Add two edges reconnecting all three components into a tree.
    """

    selected_edge_set = {
        canonical_edge(u, v) for u, v in selected_edges
    }

    selected_nodes = {
        node for edge in selected_edges for node in edge
    }

    all_instance_edges = [
        canonical_edge(u, v)
        for u, v, weight, consumption in instance.edges
    ]

    # Sorting ensures reproducible combination order.
    for removed_pair in combinations(sorted(selected_edge_set), 2):

        if deadline is not None and time.perf_counter() >= deadline:
            return

        remaining_edges = selected_edge_set - set(removed_pair)

        components = get_components(
            selected_nodes,
            remaining_edges
        )

        if len(components) != 3:
            continue

        component_number = {
            node: index
            for index, component in enumerate(components)
            for node in component
        }

        possible_added_edges = []

        for edge in all_instance_edges:

            if deadline is not None and time.perf_counter() >= deadline:
                return

            if edge in selected_edge_set:
                continue

            u, v = edge

            # Both endpoints must belong to the selected tree.
            if u not in selected_nodes or v not in selected_nodes:
                continue

            # The new edge must connect different components.
            if component_number[u] == component_number[v]:
                continue

            possible_added_edges.append(edge)

        for added_pair in combinations(possible_added_edges, 2):

            if deadline is not None and time.perf_counter() >= deadline:
                return

            # The two edges must connect all three components.
            connections = {
                canonical_edge(
                    component_number[u],
                    component_number[v]
                )
                for u, v in added_pair
            }

            if len(connections) != 2:
                continue

            candidate = calculate_move(
                instance,
                selected_edges,
                current_slack,
                removed_edges=list(removed_pair),
                added_edges=list(added_pair),
                require_improvement=require_improvement,
                statistics_counter=statistics_counter,
            )

            if candidate is not None:
                yield candidate

def generate_one_node_exchange(
    instance,
    selected_edges,
    current_slack,
    deadline=None,
    require_improvement=True,
    statistics_counter=None,
):
    """
    Replace one selected node with an unselected node.
    Reconnect the replacement node to each resulting component.
    """

    adjacency, selected_nodes = build_tree(
        instance,
        selected_edges
    )

    unselected_nodes = (
        set(range(1, instance.n + 1)) - selected_nodes
    )

    selected_edge_set = {
        canonical_edge(u, v) for u, v in selected_edges
    }

    for old_node in sorted(selected_nodes):

        if deadline is not None and time.perf_counter() >= deadline:
            return

        incident_edges = [
            canonical_edge(old_node, neighbor)
            for neighbor in adjacency[old_node]
        ]

        remaining_edges = (
            selected_edge_set - set(incident_edges)
        )

        remaining_nodes = selected_nodes - {old_node}

        components = get_components(
            remaining_nodes,
            remaining_edges
        )

        for new_node in sorted(unselected_nodes):

            if deadline is not None and time.perf_counter() >= deadline:
                return

            possible_connections = []

            for component in components:

                connections = [
                    canonical_edge(node, new_node)
                    for node in sorted(component)
                    if canonical_edge(node, new_node)
                    in instance.edge_lookup
                ]

                possible_connections.append(connections)

            if any(
                not connections
                for connections in possible_connections
            ):
                continue

            for added_edges in product(*possible_connections):

                if deadline is not None and time.perf_counter() >= deadline:
                    return

                if len(set(added_edges)) != len(components):
                    continue

                candidate = calculate_move(
                    instance,
                    selected_edges,
                    current_slack,
                    removed_edges=incident_edges,
                    added_edges=list(added_edges),
                    removed_nodes=[old_node],
                    added_nodes=[new_node],
                    require_improvement=require_improvement,
                    statistics_counter=statistics_counter,
                )

                if candidate is not None:
                    yield candidate

def generate_moves(
    instance,
    selected_edges,
    current_slack,
    neighborhood,
    deadline=None,
    require_improvement=True,
    statistics_counter=None,
):
    """
    Generate feasible neighbors for the selected neighborhood.
    The optional statistics_counter records candidate moves that
    reach delta evaluation, even when they are subsequently rejected.
    """

    generators = {
        "one_edge_exchange": generate_one_edge_exchange,
        "two_edge_exchange": generate_two_edge_exchange,
        "one_node_exchange": generate_one_node_exchange,
    }

    if neighborhood not in generators:
        raise ValueError(f"Unknown neighborhood: {neighborhood}")

    yield from generators[neighborhood](
        instance,
        selected_edges,
        current_slack,
        deadline,
        require_improvement,
        statistics_counter,
    )


def local_search(
    instance,
    initial_edges,
    neighborhood="one_edge_exchange",
    improvement="first",
    max_iterations=1000,
    time_limit=None,
    deadline=None,
):
    """
    Local search using first-improvement or best-improvement.
    Stops when no improving neighbor exists, the iteration limit
    is reached, or the time limit/deadline is reached.
    """

    if neighborhood not in NEIGHBORHOODS:
        raise ValueError(f"Unknown neighborhood: {neighborhood}")

    if improvement not in ("first", "best"):
        raise ValueError("improvement must be 'first' or 'best'.")

    if max_iterations < 0:
        raise ValueError("max_iterations must be nonnegative.")

    if time_limit is not None and time_limit <= 0:
        raise ValueError("time_limit must be positive.")

    current_edges = [
        canonical_edge(u, v) for u, v in initial_edges
    ]

    initial_evaluation = evaluate_solution(
        instance,
        current_edges
    )

    if not initial_evaluation["valid"]:
        raise ValueError(initial_evaluation["reason"])

    if not initial_evaluation["feasible"]:
        raise ValueError("Initial solution must be feasible.")

    current_objective = initial_evaluation["objective"]
    current_slack = initial_evaluation["slack"].copy()

    start_time = time.perf_counter()

    # Use the earlier of the supplied absolute deadline
    # and the optional local time limit.
    local_deadline = (
        start_time + time_limit
        if time_limit is not None
        else None
    )

    if deadline is not None:
        local_deadline = (
            deadline
            if local_deadline is None
            else min(deadline, local_deadline)
        )

    iterations = 0

    statistics_counter = {
        "evaluated_neighbors": 0
    }

    history = [{
        "iteration": 0,
        "objective": current_objective,
        "best_objective": current_objective,
        "min_slack": min(current_slack) if current_slack else None,
        "slack": current_slack.copy(),
        "runtime": 0.0,
    }]

    while iterations < max_iterations:

        if (
            local_deadline is not None
            and time.perf_counter() >= local_deadline
        ):
            break

        best_move = None
        time_limit_reached = False

        for candidate in generate_moves(
            instance,
            current_edges,
            current_slack,
            neighborhood,
            local_deadline,
            require_improvement=True,
            statistics_counter=statistics_counter,
        ):

            if (
                local_deadline is not None
                and time.perf_counter() >= local_deadline
            ):
                time_limit_reached = True
                break

            if improvement == "first":
                best_move = candidate
                break

            if (
                best_move is None
                or candidate["delta"] < best_move["delta"]
            ):
                best_move = candidate

        # Do not accept a partially scanned best-improvement neighborhood.
        if time_limit_reached:
            break

        if (
            local_deadline is not None
            and time.perf_counter() >= local_deadline
        ):
            break

        if best_move is None:
            break

        current_edges = best_move["edges"]
        current_slack = best_move["slack"]
        current_objective += best_move["delta"]

        iterations += 1

        history.append({
            "iteration": iterations,
            "objective": current_objective,
            "best_objective": current_objective,
            "min_slack": min(current_slack) if current_slack else None,
            "slack": current_slack.copy(),
            "runtime": time.perf_counter() - start_time,
        })

    final_evaluation = evaluate_solution(
        instance,
        current_edges
    )

    runtime = time.perf_counter() - start_time

    return {
        "edges": current_edges,
        "evaluation": final_evaluation,
        "iterations": iterations,
        "evaluated_neighbors": statistics_counter[
            "evaluated_neighbors"
        ],
        "runtime": runtime,
        "history": history,
        "neighborhood": neighborhood,
        "improvement": improvement,
    }
