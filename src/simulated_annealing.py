import math
import random
import time
from rc_kst import evaluate_solution
from local_search import NEIGHBORHOODS, generate_moves

def random_feasible_neighbor(
    instance,
    current_edges,
    current_slack,
    rng,
    deadline=None,
    candidate_limit=200,
    statistics_counter=None,
):
    """
    Select a random feasible neighbor using reservoir sampling.
    Both improving and worsening feasible moves are allowed.
    statistics_counter counts all candidate moves reaching
    delta evaluation, including candidates rejected as infeasible.
    """

    neighborhood = rng.choice(NEIGHBORHOODS)

    selected_neighbor = None
    candidates_seen = 0

    if statistics_counter is None:
        statistics_counter = {
            "evaluated_neighbors": 0
        }

    for candidate in generate_moves(
        instance,
        current_edges,
        current_slack,
        neighborhood,
        deadline=deadline,
        require_improvement=False,
        statistics_counter=statistics_counter,
    ):

        if deadline is not None and time.perf_counter() >= deadline:
            break

        candidates_seen += 1

        # Reservoir sampling.
        if rng.randrange(candidates_seen) == 0:
            selected_neighbor = candidate

        if candidates_seen >= candidate_limit:
            break

    return selected_neighbor


def simulated_annealing(
    instance,
    initial_edges,
    initial_temperature=10.0,
    cooling_rate=0.95,
    iterations_per_temperature=20,
    max_levels=100,
    seed=None,
    deadline=None,
):
    """
    Simulated Annealing for the Resource-Constrained k-Subtree Problem.
    Improving moves are always accepted.
    Worsening moves are accepted using the Metropolis probability.
    The best solution is stored separately from the current solution.
    Iterations count attempted neighbor-generation steps.
    Evaluated neighbors count candidate moves reaching delta
    evaluation, not only the selected neighbor.
    """

    if initial_temperature <= 0:
        raise ValueError("Initial temperature must be positive.")

    if not 0 < cooling_rate < 1:
        raise ValueError("Cooling rate must be between 0 and 1.")

    if iterations_per_temperature <= 0 or max_levels <= 0:
        raise ValueError(
            "Iteration and temperature limits must be positive."
        )

    start_time = time.perf_counter()
    rng = random.Random(seed)

    # Initial Solution

    current_edges = list(initial_edges)

    current_evaluation = evaluate_solution(
        instance,
        current_edges
    )

    if not current_evaluation["valid"]:
        raise ValueError(current_evaluation["reason"])

    if not current_evaluation["feasible"]:
        raise ValueError("Initial solution must be feasible.")

    current_objective = current_evaluation["objective"]
    current_slack = current_evaluation["slack"].copy()

    best_edges = list(current_edges)
    best_evaluation = current_evaluation
    best_objective = current_objective

    # Initialize Search

    temperature = initial_temperature

    iterations = 0
    accepted_moves = 0
    accepted_worse_moves = 0

    statistics_counter = {
        "evaluated_neighbors": 0
    }

    history = [{
        "iteration": 0,
        "objective": current_objective,
        "best_objective": best_objective,
        "temperature": temperature,
        "slack": current_slack.copy(),
        "min_slack": min(current_slack) if current_slack else None,
        "runtime": time.perf_counter() - start_time,
    }]

    # Simulated Annealing Loop

    for level in range(max_levels):

        if deadline is not None and time.perf_counter() >= deadline:
            break

        for _ in range(iterations_per_temperature):

            if deadline is not None and time.perf_counter() >= deadline:
                break

            # One iteration is one attempted neighbor-generation step.
            iterations += 1

            neighbor = random_feasible_neighbor(
                instance,
                current_edges,
                current_slack,
                rng,
                deadline=deadline,
                statistics_counter=statistics_counter,
            )

            if deadline is not None and time.perf_counter() >= deadline:
                break

            # No feasible neighbor was found in the selected neighborhood.
            if neighbor is None:

                history.append({
                    "iteration": iterations,
                    "objective": current_objective,
                    "best_objective": best_objective,
                    "temperature": temperature,
                    "slack": current_slack.copy(),
                    "min_slack": (
                        min(current_slack)
                        if current_slack
                        else None
                    ),
                    "runtime": time.perf_counter() - start_time,
                })

                continue

            delta = neighbor["delta"]
            accept = False

            # Always accept improving moves.
            if delta < 0:
                accept = True

            # Accept worsening moves with the Metropolis probability.
            elif delta > 0:
                probability = math.exp(-delta / temperature)

                if rng.random() < probability:
                    accept = True

            # Accept equal-quality moves.
            else:
                accept = True

            if accept:

                current_edges = neighbor["edges"]
                current_slack = neighbor["slack"]
                current_objective += delta

                accepted_moves += 1

                if delta > 0:
                    accepted_worse_moves += 1

                # Update the best solution separately.
                if current_objective < best_objective:

                    best_objective = current_objective
                    best_edges = list(current_edges)

                    best_evaluation = evaluate_solution(
                        instance,
                        best_edges
                    )

            # Record the current and best objective values.
            history.append({
                "iteration": iterations,
                "objective": current_objective,
                "best_objective": best_objective,
                "temperature": temperature,
                "slack": current_slack.copy(),
                "min_slack": (
                    min(current_slack)
                    if current_slack
                    else None
                ),
                "runtime": time.perf_counter() - start_time,
            })

        # Geometric cooling.
        temperature *= cooling_rate

    # Verify the Best Solution

    best_evaluation = evaluate_solution(
        instance,
        best_edges
    )

    runtime = time.perf_counter() - start_time

    return {
        "edges": best_edges,
        "evaluation": best_evaluation,
        "iterations": iterations,
        "evaluated_neighbors": statistics_counter[
            "evaluated_neighbors"
        ],
        "accepted_moves": accepted_moves,
        "accepted_worse_moves": accepted_worse_moves,
        "runtime": runtime,
        "best_objective": best_objective,
        "history": history,
        "final_temperature": temperature,
    }
