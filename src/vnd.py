import time
from local_search import local_search

def variable_neighborhood_descent(
    instance,
    initial_edges,
    neighborhoods=None,
    deadline=None
):
    """
    Variable Neighborhood Descent (VND).
    Uses best improvement in each neighborhood.
    When an improvement is found, the search returns
    to the first neighborhood.
    """

    start_time = time.perf_counter()

    if neighborhoods is None:
        neighborhoods = (
            "one_edge_exchange",
            "two_edge_exchange",
            "one_node_exchange",
        )

    current_edges = list(initial_edges)

    # Evaluate the starting solution.
    current_result = local_search(
        instance,
        current_edges,
        neighborhood=neighborhoods[0],
        improvement="best",
        max_iterations=0,
        deadline=deadline
    )

    current_evaluation = current_result["evaluation"]

    if (
        not current_evaluation["valid"]
        or not current_evaluation["feasible"]
    ):
        raise ValueError("VND requires a feasible initial solution.")

    current_objective = current_evaluation["objective"]

    total_iterations = 0
    total_evaluated_neighbors = 0

    history = [{
        "iteration": 0,
        "objective": current_objective,
        "best_objective": current_objective,
        "slack": list(current_evaluation["slack"]),
        "min_slack": min(current_evaluation["slack"]),
        "runtime": time.perf_counter() - start_time,
    }]

    neighborhood_index = 0

    while neighborhood_index < len(neighborhoods):

        if deadline is not None and time.perf_counter() >= deadline:
            break

        neighborhood = neighborhoods[neighborhood_index]

        # Find the best improving neighbor in this neighborhood.
        result = local_search(
            instance,
            current_edges,
            neighborhood=neighborhood,
            improvement="best",
            max_iterations=1,
            deadline=deadline
        )

        total_iterations += result["iterations"]
        total_evaluated_neighbors += result["evaluated_neighbors"]

        new_evaluation = result["evaluation"]

        # Accept an improving feasible solution.
        if (
            new_evaluation["valid"]
            and new_evaluation["feasible"]
            and new_evaluation["objective"] < current_objective
        ):
            current_edges = list(result["edges"])
            current_evaluation = new_evaluation
            current_objective = new_evaluation["objective"]

            history.append({
                "iteration": total_iterations,
                "objective": current_objective,
                "best_objective": current_objective,
                "slack": list(current_evaluation["slack"]),
                "min_slack": min(current_evaluation["slack"]),
                "runtime": time.perf_counter() - start_time,
            })

            # Restart from the first neighborhood.
            neighborhood_index = 0

        else:
            # No improvement: try the next neighborhood.
            neighborhood_index += 1

            history.append({
                "iteration": total_iterations,
                "objective": current_objective,
                "best_objective": current_objective,
                "slack": list(current_evaluation["slack"]),
                "min_slack": min(current_evaluation["slack"]),
                "runtime": time.perf_counter() - start_time,
            })

    runtime = time.perf_counter() - start_time

    return {
        "edges": current_edges,
        "evaluation": current_evaluation,
        "iterations": total_iterations,
        "evaluated_neighbors": total_evaluated_neighbors,
        "runtime": runtime,
        "history": history,
        "neighborhoods": neighborhoods,
    }
