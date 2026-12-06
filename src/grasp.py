import random
import time
from randomized import randomized_construct
from vnd import variable_neighborhood_descent

def grasp(
    instance,
    alpha=0.2,
    max_iterations=20,
    seed=None,
    deadline=None
):
    """
    Greedy Randomized Adaptive Search Procedure (GRASP).
    Each iteration:
    1. Constructs a randomized greedy solution.
    2. Checks its feasibility.
    3. Improves it using Variable Neighborhood Descent.
    4. Keeps the best solution found.
    """

    start_time = time.perf_counter()
    rng = random.Random(seed)

    best_solution = None
    best_objective = float("inf")

    completed_iterations = 0
    feasible_constructions = 0
    improved_solutions = 0
    total_evaluated_neighbors = 0
    total_construction_evaluated_neighbors = 0
    total_vnd_evaluated_neighbors = 0
    total_vnd_iterations = 0

    best_history = []
    history = []

    for iteration in range(max_iterations):

        if deadline is not None and time.perf_counter() >= deadline:
            break

        # 1. Randomized Construction of a Greedy Solution

        construction_seed = rng.randint(0, 2**31 - 1)

        constructed = randomized_construct(
            instance,
            alpha=alpha,
            seed=construction_seed,
            deadline=deadline
        )

        if constructed is None:
            break

        construction_evaluated = constructed.get(
            "evaluated_neighbors", 0
        )

        total_construction_evaluated_neighbors += construction_evaluated

        if deadline is not None and time.perf_counter() >= deadline:
            break

        evaluation = constructed["evaluation"]

        if not evaluation["valid"] or not evaluation["feasible"]:

            completed_iterations += 1

            if best_solution is not None:
                best_slack = list(best_solution["evaluation"]["slack"])

                history.append({
                    "iteration": completed_iterations,
                    "objective": best_objective,
                    "best_objective": best_objective,
                    "slack": best_slack,
                    "min_slack": min(best_slack),
                    "runtime": time.perf_counter() - start_time,
                })

            continue

        feasible_constructions += 1

        # 2. Variable Neighborhood Descent (VND) Improvement of the Constructed Solution

        improved = variable_neighborhood_descent(
            instance,
            constructed["edges"],
            deadline=deadline
        )

        total_vnd_iterations += improved["iterations"]
        total_vnd_evaluated_neighbors += improved["evaluated_neighbors"]

        if deadline is not None and time.perf_counter() >= deadline:
            break

        improved_evaluation = improved["evaluation"]

        if (
            not improved_evaluation["valid"]
            or not improved_evaluation["feasible"]
        ):
            completed_iterations += 1
            continue

        # 3. Update the best solution found so far.

        objective = improved_evaluation["objective"]

        if objective < best_objective:

            best_objective = objective

            best_solution = {
                "edges": list(improved["edges"]),
                "evaluation": improved_evaluation
            }

            improved_solutions += 1
            best_history.append(best_objective)

        completed_iterations += 1

        # Record the best solution found so far.
        if best_solution is not None:
            best_slack = list(best_solution["evaluation"]["slack"])

            history.append({
                "iteration": completed_iterations,
                "objective": best_objective,
                "best_objective": best_objective,
                "slack": best_slack,
                "min_slack": min(best_slack),
                "runtime": time.perf_counter() - start_time,
            })

        if deadline is not None and time.perf_counter() >= deadline:
            break

    runtime = time.perf_counter() - start_time

    total_evaluated_neighbors = (
        total_construction_evaluated_neighbors
        + total_vnd_evaluated_neighbors
    )

    return {
        "best": best_solution,
        "iterations": completed_iterations,
        "feasible_constructions": feasible_constructions,
        "improved_solutions": improved_solutions,
        "total_vnd_iterations": total_vnd_iterations,
        "evaluated_neighbors": total_evaluated_neighbors,
        "construction_evaluated_neighbors": total_construction_evaluated_neighbors,
        "vnd_evaluated_neighbors": total_vnd_evaluated_neighbors,
        "runtime": runtime,
        "best_history": best_history,
        "history": history,
        "alpha": alpha
    }
