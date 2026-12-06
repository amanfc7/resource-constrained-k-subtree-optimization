
from pathlib import Path
from dataclasses import dataclass

@dataclass
class Instance:
    n: int
    edge_count: int
    k: int
    m: int

    # Node resources: node_resources[v][l]
    node_resources: list

    # Edge data: (u, v, weight, resource_consumption)
    edges: list

    # Fast edge lookup: edge_lookup[(u, v)]
    edge_lookup: dict


def read_instance(filename):
    """Read an RC-k-ST instance from a text file."""

    path = Path(filename)

    with path.open("r", encoding="utf-8") as file:
        lines = [
            line.strip()
            for line in file
            if line.strip() and not line.strip().startswith("#")
        ]

    position = 0

    # First line: n, number of edges, k, number of resources
    n, edge_count, k, m = map(int, lines[position].split())
    position += 1

    # Read node resources
    node_resources = []

    for _ in range(n):
        resources = list(map(int, lines[position].split()))
        position += 1

        if len(resources) != m:
            raise ValueError("Incorrect number of node resources.")

        node_resources.append(resources)

    # Read edges
    edges = []
    edge_lookup = {}

    for _ in range(edge_count):
        values = list(map(int, lines[position].split()))
        position += 1

        if len(values) != 3 + m:
            raise ValueError("Incorrect number of edge values.")

        u, v, weight = values[:3]
        consumption = values[3:]

        if not (1 <= u <= n and 1 <= v <= n):
            raise ValueError("Invalid edge endpoint.")

        if u == v:
            raise ValueError("Self-loops are not allowed.")

        key = (min(u, v), max(u, v))

        if key in edge_lookup:
            raise ValueError("Duplicate edge found.")

        edge = (u, v, weight, consumption)

        edges.append(edge)
        edge_lookup[key] = edge

    if position != len(lines):
        raise ValueError("Unexpected additional data in instance.")

    return Instance(
        n=n,
        edge_count=edge_count,
        k=k,
        m=m,
        node_resources=node_resources,
        edges=edges,
        edge_lookup=edge_lookup
    )


def evaluate_solution(instance, selected_edges):
    """
    Evaluate a candidate tree.

    selected_edges: list of (u, v) pairs.

    Returns:
        dictionary containing validity, feasibility,
        objective, resource slack and selected nodes.
    """

    selected_edges = [
        (min(u, v), max(u, v))
        for u, v in selected_edges
    ]

    if len(set(selected_edges)) != len(selected_edges):
        return {"valid": False, "reason": "Duplicate selected edge."}

    # Check that all selected edges exist
    edge_data = []

    for edge in selected_edges:
        if edge not in instance.edge_lookup:
            return {"valid": False, "reason": f"Unknown edge: {edge}"}

        edge_data.append(instance.edge_lookup[edge])

    # The selected node set is implied by edge endpoints
    selected_nodes = set()

    for u, v in selected_edges:
        selected_nodes.add(u)
        selected_nodes.add(v)

    if len(selected_nodes) != instance.k:
        return {
            "valid": False,
            "reason": "The solution does not contain exactly k nodes."
        }

    if len(selected_edges) != instance.k - 1:
        return {
            "valid": False,
            "reason": "A tree with k nodes must have k-1 edges."
        }

    # Build adjacency list
    adjacency = {v: [] for v in selected_nodes}

    for u, v, weight, consumption in edge_data:
        adjacency[u].append(v)
        adjacency[v].append(u)

    # Check connectivity using DFS
    start = next(iter(selected_nodes))
    visited = set()
    stack = [start]

    while stack:
        node = stack.pop()

        if node in visited:
            continue

        visited.add(node)

        for neighbor in adjacency[node]:
            if neighbor not in visited:
                stack.append(neighbor)

    if len(visited) != instance.k:
        return {
            "valid": False,
            "reason": "The selected graph is disconnected."
        }

    # Calculate objective and resource slack
    total_weight = 0
    slack = [0] * instance.m

    # Resources provided by selected nodes
    for node in selected_nodes:
        for resource in range(instance.m):
            slack[resource] += instance.node_resources[node - 1][resource]

    # Resources consumed by selected edges
    for u, v, weight, consumption in edge_data:
        total_weight += weight

        for resource in range(instance.m):
            slack[resource] -= consumption[resource]

    feasible = all(value >= 0 for value in slack)

    return {
        "valid": True,
        "feasible": feasible,
        "objective": total_weight,
        "slack": slack,
        "selected_nodes": sorted(selected_nodes),
        "selected_edges": selected_edges
    }


def write_solution(instance_filename, selected_edges, output_filename):
    """
    Write a solution in the required assignment format.

    First line: instance filename without extension.
    Following lines: selected edges.
    """

    instance_name = Path(instance_filename).stem

    with Path(output_filename).open("w", encoding="utf-8") as file:
        file.write(instance_name + "\n")

        for u, v in selected_edges:
            file.write(f"{u} {v}\n")
