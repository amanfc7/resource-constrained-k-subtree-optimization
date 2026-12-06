
from pathlib import Path
import time
import csv
import json
import random
import statistics

from rc_kst import read_instance, write_solution
from deterministic import deterministic_construct
from randomized import randomized_restarts
from beam_search import beam_search_construct
from local_search import local_search
from vnd import variable_neighborhood_descent
from grasp import grasp
from simulated_annealing import simulated_annealing


# Folders
ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "instances" / "train"
TEST_DIR = ROOT / "instances" / "test"
COMPETITION_DIR = ROOT / "instances" / "competition"
OUTPUT_DIR = ROOT / "results" / "solutions"
LOG_DIR = ROOT / "results" / "logs"

for folder in [OUTPUT_DIR, LOG_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# Run mode: "train", "test", or "competition"
RUN_MODE = "competition"  # Change this to "train" or "test" as needed

# General parameters
INSTANCES_PER_SIZE = 6  # Training and test selection
SELECTION_SEED = 42     # Reproducible training/test selection and competition seed
INSTANCE_TIME_LIMIT = 600  # Applies to train, test and competition
SEEDS = [11, 22, 33]    # Repeated randomized runs

# Training parameters
RANDOMIZED_ALPHA = 0.2
RANDOMIZED_ATTEMPTS = 100
GRASP_ALPHAS = [0.1, 0.2, 0.4, 0.7]
GRASP_TRAIN_ITERATIONS = 20
BEAM_WIDTHS = [1, 5, 10, 20]
SA_SETTINGS = [(10.0, 0.90), (10.0, 0.95), (10.0, 0.99)]

NEIGHBORHOODS = [
    "one_edge_exchange",
    "two_edge_exchange",
    "one_node_exchange",
]

VND_ORDERS = [
    ("one_edge_exchange", "two_edge_exchange", "one_node_exchange"),
    ("one_edge_exchange", "one_node_exchange", "two_edge_exchange"),
    ("one_node_exchange", "one_edge_exchange", "two_edge_exchange"),
]

# Final test parameters (selected using training results)
TEST_RANDOMIZED_ALPHA = 0.2
TEST_RANDOMIZED_ATTEMPTS = 100
TEST_BEAM_WIDTH = 10
TEST_LOCAL_NEIGHBORHOOD = "one_edge_exchange"
TEST_LOCAL_IMPROVEMENT = "first"
TEST_VND_ORDER = (
    "one_edge_exchange",
    "one_node_exchange",
    "two_edge_exchange",
)
TEST_GRASP_ALPHA = 0.1
TEST_GRASP_ITERATIONS = 10
TEST_SA_TEMPERATURE = 10.0
TEST_SA_COOLING_RATE = 0.95
TEST_SA_ITERATIONS_PER_TEMPERATURE = 5
TEST_SA_MAX_LEVELS = 30

if RUN_MODE in ("train", "test", "competition"):
    RUN_SPLIT = RUN_MODE
else:
    raise ValueError("RUN_MODE must be 'train', 'test', or 'competition'.")


# Instance discovery
def get_instance_id(instance_path):
    return f"{instance_path.parent.name}_{instance_path.stem}"


def get_instance_files():
    base_dir = TRAIN_DIR if RUN_SPLIT == "train" else TEST_DIR
    if not base_dir.exists():
        print(f"Instance directory not found: {base_dir}")
        return []

    size_folders = [
        folder for folder in base_dir.iterdir()
        if folder.is_dir() and any(folder.glob("*.txt"))
    ]
    size_folders.sort(
        key=lambda folder: (0, int(folder.name))
        if folder.name.isdigit() else (1, folder.name)
    )

    rng = random.Random(SELECTION_SEED)
    selected_files, selection_rows = [], []

    for folder in size_folders:
        candidates = sorted(folder.glob("*.txt"))

        if RUN_SPLIT in ("train", "test"):
            if len(candidates) < INSTANCES_PER_SIZE:
                print(f"Warning: {folder.name} has only {len(candidates)} instances.")
            number_to_select = min(INSTANCES_PER_SIZE, len(candidates))
            selected = sorted(rng.sample(candidates, number_to_select),
                              key=lambda path: path.name)
        else:
            selected = candidates

        selected_files.extend(selected)

        for path in selected:
            selection_rows.append({
                "split": RUN_SPLIT,
                "size": folder.name,
                "filename": path.name,
                "selection_seed": SELECTION_SEED if RUN_SPLIT in ("train", "test") else "all_instances",
            })

        print(f"Size {folder.name}: selected {len(selected)} of {len(candidates)} instances.")

    selection_file = LOG_DIR / f"{RUN_SPLIT}_selected_instances.csv"
    if selection_rows:
        save_csv(selection_file, selection_rows)
        print(f"Selected instances saved to: {selection_file}")

    return selected_files


# Result helpers
def unwrap_solution(result):
    while isinstance(result, dict):
        if "edges" in result and "evaluation" in result:
            return result
        result = result.get("best")
        if result is None:
            return None
    return None


def is_feasible_solution(solution):
    if solution is None:
        return False
    evaluation = solution.get("evaluation", {})
    return evaluation.get("valid", False) and evaluation.get("feasible", False)


def get_min_slack(evaluation):
    slack = evaluation.get("slack")
    return min(slack) if slack else None


def save_csv(filename, rows):
    if not rows:
        return
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def get_run_deadline(instance_deadline, budget_state):
    remaining_time = max(0.0, instance_deadline - time.perf_counter())
    remaining_runs = max(1, budget_state["remaining_runs"])
    budget_state["remaining_runs"] = max(0, budget_state["remaining_runs"] - 1)
    allocated_time = remaining_time / remaining_runs
    return min(instance_deadline, time.perf_counter() + allocated_time)


def save_history(instance_name, algorithm, history, history_rows):
    if not history:
        return

    for index, entry in enumerate(history):
        if isinstance(entry, dict):
            objective = entry.get("objective")
            best_objective = entry.get("best_objective")
            slack = entry.get("slack")
            min_slack = entry.get("min_slack")
            iteration = entry.get("iteration", index)
            temperature = entry.get("temperature")
            runtime = entry.get("runtime")
        else:
            objective = entry
            best_objective = slack = min_slack = temperature = runtime = None
            iteration = index

        if isinstance(slack, list):
            min_slack = min(slack) if slack else None
            slack_text = json.dumps(slack)
        else:
            slack_text = None

        history_rows.append({
            "instance": instance_name,
            "algorithm": algorithm,
            "iteration": iteration,
            "objective": objective,
            "best_objective": best_objective,
            "min_slack": min_slack,
            "slack": slack_text,
            "temperature": temperature,
            "runtime": runtime,
        })


def record_result(instance_path, algorithm, result, elapsed, result_rows,
                  history_rows, parameters="", instance_size=None):
    instance_id = get_instance_id(instance_path)
    solution = unwrap_solution(result)

    if solution is None:
        result_rows.append({
            "instance": instance_id,
            "instance_size": instance_size,
            "algorithm": algorithm,
            "parameters": parameters,
            "status": "no_solution_or_timeout",
            "objective": None,
            "runtime": round(elapsed, 4),
            "iterations": result.get("iterations", result.get("attempts"))
            if isinstance(result, dict) else None,
            "evaluated_neighbors": result.get("evaluated_neighbors")
            if isinstance(result, dict) else None,
            "min_slack": None,
            "slack": None,
        })
        if isinstance(result, dict):
            save_history(instance_id, algorithm, result.get("history"), history_rows)
        return None

    evaluation = solution.get("evaluation", {})
    if not evaluation.get("valid", False):
        status = "invalid"
    elif not evaluation.get("feasible", False):
        status = "infeasible"
    else:
        status = "feasible"

    objective = evaluation.get("objective")
    slack = evaluation.get("slack")
    runtime = result.get("runtime", elapsed) if isinstance(result, dict) else elapsed
    iterations = result.get("iterations", result.get("attempts")) if isinstance(result, dict) else None
    evaluated_neighbors = result.get("evaluated_neighbors") if isinstance(result, dict) else None

    result_rows.append({
        "instance": instance_id,
        "instance_size": instance_size,
        "algorithm": algorithm,
        "parameters": parameters,
        "status": status,
        "objective": objective,
        "runtime": round(runtime, 4),
        "iterations": iterations,
        "evaluated_neighbors": evaluated_neighbors,
        "min_slack": get_min_slack(evaluation),
        "slack": json.dumps(slack) if slack is not None else None,
    })

    if status == "feasible":
        output_file = OUTPUT_DIR / f"{RUN_SPLIT}_{instance_id}_{algorithm}.txt"
        try:
            write_solution(instance_path, solution["edges"], output_file)
        except Exception as error:
            print(f"Could not save solution: {error}")

    if isinstance(result, dict):
        save_history(instance_id, algorithm, result.get("history"), history_rows)

    return solution if status == "feasible" else None


# Run one experiment
def run_experiment(instance_path, algorithm, function, parameters, instance,
                   instance_deadline, result_rows, history_rows, budget_state,
                   **kwargs):
    if time.perf_counter() >= instance_deadline:
        budget_state["remaining_runs"] = max(0, budget_state["remaining_runs"] - 1)
        print(f"  Skipping {algorithm}: instance time limit reached.")
        return None

    start = time.perf_counter()
    deadline = get_run_deadline(instance_deadline, budget_state)

    try:
        result = function(instance=instance, deadline=deadline, **kwargs)
    except Exception as error:
        elapsed = time.perf_counter() - start
        print(f"  ERROR in {algorithm}: {error}")
        result_rows.append({
            "instance": get_instance_id(instance_path),
            "instance_size": instance.n,
            "algorithm": algorithm,
            "parameters": parameters,
            "status": "error",
            "objective": None,
            "runtime": round(elapsed, 4),
            "iterations": None,
            "evaluated_neighbors": None,
            "min_slack": None,
            "slack": None,
        })
        return None

    elapsed = time.perf_counter() - start
    solution = record_result(
        instance_path, algorithm, result, elapsed,
        result_rows, history_rows, parameters, instance.n
    )

    if solution is not None:
        print(f"  {algorithm}: objective={solution['evaluation']['objective']}, runtime={elapsed:.2f}s")
    else:
        print(f"  {algorithm}: no feasible result")

    return solution


# Gap calculation
def add_gaps(rows):
    best_by_instance = {}

    for row in rows:
        if row["status"] != "feasible" or row["objective"] is None:
            continue
        key = row["instance"]
        if key not in best_by_instance or row["objective"] < best_by_instance[key]:
            best_by_instance[key] = row["objective"]

    for row in rows:
        best = best_by_instance.get(row["instance"])
        objective = row["objective"]

        if row["status"] == "feasible" and best is not None and objective is not None:
            row["gap_percent"] = (
                round(100 * (objective - best) / abs(best), 4)
                if best != 0 else (0.0 if objective == best else None)
            )
        else:
            row["gap_percent"] = None


# Average summary
def get_algorithm_family(algorithm):
    prefixes = {
        "deterministic": "deterministic",
        "randomized": "randomized",
        "beam": "beam_search",
        "local": "local_search",
        "vnd": "vnd",
        "grasp": "grasp",
        "sa": "simulated_annealing",
    }
    for prefix, family in prefixes.items():
        if algorithm.startswith(prefix):
            return family
    return algorithm


def remove_seed_parameter(parameters):
    if not parameters:
        return ""
    return ",".join(
        part.strip() for part in parameters.split(",")
        if not part.strip().startswith("seed=")
    )


def calculate_std(values):
    return round(statistics.stdev(values), 4) if len(values) >= 2 else None


def create_average_summary(rows):
    groups = {}
    for row in rows:
        family = get_algorithm_family(row["algorithm"])
        parameters = remove_seed_parameter(row.get("parameters", ""))
        size = row.get("instance_size")
        groups.setdefault((family, parameters, size), []).append(row)

    summary = []
    for (algorithm, parameters, size), group in groups.items():
        feasible_group = [row for row in group if row["status"] == "feasible"]
        objectives = [row["objective"] for row in feasible_group if row["objective"] is not None]
        runtimes = [row["runtime"] for row in group if row["runtime"] is not None]
        gaps = [row["gap_percent"] for row in feasible_group if row.get("gap_percent") is not None]
        iterations = [row["iterations"] for row in group if row.get("iterations") is not None]
        evaluated_neighbors = [
            row["evaluated_neighbors"] for row in group
            if row.get("evaluated_neighbors") is not None
        ]

        summary.append({
            "algorithm": algorithm,
            "parameters": parameters,
            "instance_size": size,
            "total_runs": len(group),
            "feasible_runs": len(feasible_group),
            "success_rate_percent": round(100 * len(feasible_group) / len(group), 2) if group else None,
            "average_objective": round(statistics.mean(objectives), 4) if objectives else None,
            "objective_std": calculate_std(objectives),
            "average_runtime": round(statistics.mean(runtimes), 4) if runtimes else None,
            "runtime_std": calculate_std(runtimes),
            "average_gap_percent": round(statistics.mean(gaps), 4) if gaps else None,
            "average_iterations": round(statistics.mean(iterations), 2) if iterations else None,
            "average_evaluated_neighbors": round(statistics.mean(evaluated_neighbors), 2)
            if evaluated_neighbors else None,
        })

    return summary


# Save experiment outputs
def save_experiment_outputs(split, all_results, all_histories):
    add_gaps(all_results)

    overall_file = LOG_DIR / f"{split}_all_results.csv"
    overall_history_file = LOG_DIR / f"{split}_all_histories.csv"
    average_file = LOG_DIR / f"{split}_average_summary.csv"

    save_csv(overall_file, all_results)
    save_csv(overall_history_file, all_histories)
    save_csv(average_file, create_average_summary(all_results))

    print("\n======================================")
    print(f"{split.upper()} EXPERIMENTS FINISHED")
    print("======================================")
    print(f"Results: {overall_file}")
    print(f"Histories: {overall_history_file}")
    print(f"Average summary: {average_file}")
    print(f"Solutions folder: {OUTPUT_DIR}")


# Training experiments
def run_training_experiments():
    instance_files = get_instance_files()
    if not instance_files:
        print("No training instance files found.")
        return

    print("\n======================================")
    print("TRAINING PARAMETER EXPERIMENTS")
    print("======================================")
    print(f"Instances: {len(instance_files)}")
    print(f"Time limit per instance: {INSTANCE_TIME_LIMIT}s")

    all_results, all_histories = [], []

    for instance_number, instance_path in enumerate(instance_files, start=1):
        instance_id = get_instance_id(instance_path)
        print("\n--------------------------------------")
        print(f"Instance {instance_number}/{len(instance_files)}: {instance_id}")
        print("--------------------------------------")

        instance = read_instance(instance_path)
        instance_start = time.perf_counter()
        instance_deadline = instance_start + INSTANCE_TIME_LIMIT
        rows, history_rows = [], []
        budget_state = {"remaining_runs": 38}

        # 1. Deterministic construction
        print("\n1. Deterministic construction")
        deterministic_solution = run_experiment(
            instance_path, "deterministic", deterministic_construct, "default",
            instance, instance_deadline, rows, history_rows, budget_state
        )

        # 2. Randomized construction
        print("\n2. Randomized construction")
        for seed in SEEDS:
            run_experiment(
                instance_path, f"randomized_seed{seed}",
                randomized_restarts, f"alpha={RANDOMIZED_ALPHA},seed={seed}",
                instance, instance_deadline, rows, history_rows, budget_state,
                alpha=RANDOMIZED_ALPHA, attempts=RANDOMIZED_ATTEMPTS, seed=seed
            )

        # 3. Beam Search
        print("\n3. Beam Search width comparison")
        for width in BEAM_WIDTHS:
            run_experiment(
                instance_path, f"beam_width{width}", beam_search_construct,
                f"beam_width={width}", instance, instance_deadline,
                rows, history_rows, budget_state, beam_width=width,
                weight_factor=1.0, resource_penalty=1000.0
            )

        # 4. Local Search
        print("\n4. Local search comparisons")
        if deterministic_solution is not None:
            for neighborhood in NEIGHBORHOODS:
                for improvement in ["first", "best"]:
                    run_experiment(
                        instance_path, f"local_{neighborhood}_{improvement}",
                        local_search,
                        f"neighborhood={neighborhood},improvement={improvement}",
                        instance, instance_deadline, rows, history_rows, budget_state,
                        initial_edges=deterministic_solution["edges"],
                        neighborhood=neighborhood, improvement=improvement,
                        max_iterations=1000
                    )
        else:
            print("  Skipped: no deterministic feasible starting solution.")
            budget_state["remaining_runs"] = max(0, budget_state["remaining_runs"] - 6)

        # 5. VND
        print("\n5. VND neighborhood order comparison")
        if deterministic_solution is not None:
            for order_number, order in enumerate(VND_ORDERS, start=1):
                run_experiment(
                    instance_path, f"vnd_order{order_number}",
                    variable_neighborhood_descent, f"order={order}",
                    instance, instance_deadline, rows, history_rows, budget_state,
                    initial_edges=deterministic_solution["edges"],
                    neighborhoods=order
                )
        else:
            print("  Skipped: no deterministic feasible starting solution.")
            budget_state["remaining_runs"] = max(0, budget_state["remaining_runs"] - 3)

        # 6. GRASP
        print("\n6. GRASP alpha comparison")
        for alpha in GRASP_ALPHAS:
            for seed in SEEDS:
                run_experiment(
                    instance_path, f"grasp_alpha{alpha}_seed{seed}", grasp,
                    f"alpha={alpha},seed={seed}", instance, instance_deadline,
                    rows, history_rows, budget_state,
                    alpha=alpha, max_iterations=GRASP_TRAIN_ITERATIONS, seed=seed
                )

        # 7. Simulated Annealing
        print("\n7. Simulated Annealing parameter comparison")
        if deterministic_solution is not None:
            for temperature, cooling in SA_SETTINGS:
                for seed in SEEDS:
                    run_experiment(
                        instance_path,
                        f"sa_T{temperature}_cool{cooling}_seed{seed}",
                        simulated_annealing,
                        f"initial_temperature={temperature},cooling_rate={cooling},seed={seed}",
                        instance, instance_deadline, rows, history_rows, budget_state,
                        initial_edges=deterministic_solution["edges"],
                        initial_temperature=temperature, cooling_rate=cooling,
                        iterations_per_temperature=5, max_levels=30, seed=seed
                    )
        else:
            print("  Skipped: no deterministic feasible starting solution.")
            budget_state["remaining_runs"] = max(0, budget_state["remaining_runs"] - 9)

        add_gaps(rows)
        result_file = LOG_DIR / f"{instance_id}_train_results.csv"
        history_file = LOG_DIR / f"{instance_id}_train_history.csv"
        save_csv(result_file, rows)
        save_csv(history_file, history_rows)
        all_results.extend(rows)
        all_histories.extend(history_rows)

        elapsed = time.perf_counter() - instance_start
        print("\nInstance finished.")
        print(f"Total runtime: {elapsed:.2f} seconds")
        print(f"Results saved: {result_file}")

        if elapsed > INSTANCE_TIME_LIMIT:
            print("WARNING: The instance exceeded its total time limit. Check deadline handling.")

    save_experiment_outputs("train", all_results, all_histories)


# Final test experiments
def run_test_experiments():
    instance_files = get_instance_files()
    if not instance_files:
        print("No test instance files found.")
        return

    print("\n======================================")
    print("FINAL TEST EXPERIMENTS")
    print("======================================")
    print(f"Instances: {len(instance_files)}")
    print(f"Time limit per instance: {INSTANCE_TIME_LIMIT}s")
    print("\nSelected final parameters:")
    print(f"Randomized construction: alpha={TEST_RANDOMIZED_ALPHA}")
    print(f"Beam width: {TEST_BEAM_WIDTH}")
    print(f"Local Search: {TEST_LOCAL_NEIGHBORHOOD}, {TEST_LOCAL_IMPROVEMENT}")
    print(f"VND order: {TEST_VND_ORDER}")
    print(f"GRASP: alpha={TEST_GRASP_ALPHA}, max_iterations={TEST_GRASP_ITERATIONS}")
    print(f"SA: T={TEST_SA_TEMPERATURE}, cooling={TEST_SA_COOLING_RATE}")

    all_results, all_histories = [], []

    for instance_number, instance_path in enumerate(instance_files, start=1):
        instance_id = get_instance_id(instance_path)
        print("\n--------------------------------------")
        print(f"Test instance {instance_number}/{len(instance_files)}: {instance_id}")
        print("--------------------------------------")

        instance = read_instance(instance_path)
        instance_start = time.perf_counter()
        instance_deadline = instance_start + INSTANCE_TIME_LIMIT
        rows, history_rows = [], []
        budget_state = {"remaining_runs": 13}

        # 1. Deterministic construction
        print("\n1. Deterministic construction")
        deterministic_solution = run_experiment(
            instance_path, "deterministic", deterministic_construct, "default",
            instance, instance_deadline, rows, history_rows, budget_state
        )

        # 2. Randomized construction
        print("\n2. Randomized construction")
        for seed in SEEDS:
            run_experiment(
                instance_path, f"randomized_seed{seed}", randomized_restarts,
                f"alpha={TEST_RANDOMIZED_ALPHA},seed={seed}",
                instance, instance_deadline, rows, history_rows, budget_state,
                alpha=TEST_RANDOMIZED_ALPHA, attempts=TEST_RANDOMIZED_ATTEMPTS,
                seed=seed
            )

        # 3. Beam Search
        print("\n3. Beam Search")
        run_experiment(
            instance_path, f"beam_width{TEST_BEAM_WIDTH}", beam_search_construct,
            f"beam_width={TEST_BEAM_WIDTH}", instance, instance_deadline,
            rows, history_rows, budget_state, beam_width=TEST_BEAM_WIDTH,
            weight_factor=1.0, resource_penalty=1000.0
        )

        # 4. Local Search
        print("\n4. Local Search")
        if deterministic_solution is not None:
            run_experiment(
                instance_path,
                f"local_{TEST_LOCAL_NEIGHBORHOOD}_{TEST_LOCAL_IMPROVEMENT}",
                local_search,
                f"neighborhood={TEST_LOCAL_NEIGHBORHOOD},improvement={TEST_LOCAL_IMPROVEMENT}",
                instance, instance_deadline, rows, history_rows, budget_state,
                initial_edges=deterministic_solution["edges"],
                neighborhood=TEST_LOCAL_NEIGHBORHOOD,
                improvement=TEST_LOCAL_IMPROVEMENT, max_iterations=1000
            )
        else:
            print("  Skipped: no deterministic feasible starting solution.")
            budget_state["remaining_runs"] = max(0, budget_state["remaining_runs"] - 1)

        # 5. VND
        print("\n5. VND")
        if deterministic_solution is not None:
            run_experiment(
                instance_path, "vnd_final_order", variable_neighborhood_descent,
                f"order={TEST_VND_ORDER}", instance, instance_deadline,
                rows, history_rows, budget_state,
                initial_edges=deterministic_solution["edges"],
                neighborhoods=TEST_VND_ORDER
            )
        else:
            print("  Skipped: no deterministic feasible starting solution.")
            budget_state["remaining_runs"] = max(0, budget_state["remaining_runs"] - 1)

        # 6. GRASP
        print("\n6. GRASP")
        for seed in SEEDS:
            run_experiment(
                instance_path, f"grasp_seed{seed}", grasp,
                f"alpha={TEST_GRASP_ALPHA},max_iterations={TEST_GRASP_ITERATIONS},seed={seed}",
                instance, instance_deadline, rows, history_rows, budget_state,
                alpha=TEST_GRASP_ALPHA, max_iterations=TEST_GRASP_ITERATIONS,
                seed=seed
            )

        # 7. Simulated Annealing
        print("\n7. Simulated Annealing")
        if deterministic_solution is not None:
            for seed in SEEDS:
                run_experiment(
                    instance_path, f"sa_final_seed{seed}", simulated_annealing,
                    f"initial_temperature={TEST_SA_TEMPERATURE},cooling_rate={TEST_SA_COOLING_RATE},seed={seed}",
                    instance, instance_deadline, rows, history_rows, budget_state,
                    initial_edges=deterministic_solution["edges"],
                    initial_temperature=TEST_SA_TEMPERATURE,
                    cooling_rate=TEST_SA_COOLING_RATE,
                    iterations_per_temperature=TEST_SA_ITERATIONS_PER_TEMPERATURE,
                    max_levels=TEST_SA_MAX_LEVELS, seed=seed
                )
        else:
            print("  Skipped: no deterministic feasible starting solution.")
            budget_state["remaining_runs"] = max(0, budget_state["remaining_runs"] - 3)

        add_gaps(rows)
        result_file = LOG_DIR / f"{instance_id}_test_results.csv"
        history_file = LOG_DIR / f"{instance_id}_test_history.csv"
        save_csv(result_file, rows)
        save_csv(history_file, history_rows)
        all_results.extend(rows)
        all_histories.extend(history_rows)

        elapsed = time.perf_counter() - instance_start
        print("\nTest instance finished.")
        print(f"Total runtime: {elapsed:.2f} seconds")
        print(f"Results saved: {result_file}")

        if elapsed > INSTANCE_TIME_LIMIT:
            print("WARNING: The instance exceeded its total time limit. Check deadline handling.")

    save_experiment_outputs("test", all_results, all_histories)


# Competition instance solutions
def run_competition_instances():
    if not COMPETITION_DIR.exists():
        print(f"Competition folder not found: {COMPETITION_DIR}")
        return

    files = sorted(COMPETITION_DIR.glob("*.txt"))

    print("\n======================================")
    print("COMPETITION INSTANCE SOLUTIONS")
    print("======================================")

    if not files:
        print("No competition instances found.")
        return

    print(f"Found {len(files)} competition instances.")

    for instance_number, instance_path in enumerate(files, start=1):
        print("\n--------------------------------------")
        print(
            f"Competition instance "
            f"{instance_number}/{len(files)}: {instance_path.name}"
        )
        print("--------------------------------------")

        try:
            instance = read_instance(instance_path)

            competition_start = time.perf_counter()
            competition_deadline = (
                competition_start + INSTANCE_TIME_LIMIT
            )

            best_solution = None
            best_objective = float("inf")

            def consider_solution(result, algorithm_name):
                nonlocal best_solution, best_objective

                candidate = unwrap_solution(result)

                if not is_feasible_solution(candidate):
                    print(f"  {algorithm_name}: no feasible solution.")
                    return

                objective = candidate["evaluation"]["objective"]

                if objective < best_objective:
                    best_solution = candidate
                    best_objective = objective

                    print(
                        f"  New best from {algorithm_name}: "
                        f"{objective}"
                    )
                else:
                    print(
                        f"  {algorithm_name}: feasible objective "
                        f"{objective}; current best={best_objective}"
                    )

            def run_stage(name, seconds, function, **kwargs):
                now = time.perf_counter()

                if now >= competition_deadline:
                    print(f"  {name}: skipped, deadline reached.")
                    return

                stage_deadline = min(
                    competition_deadline,
                    now + seconds
                )

                print(f"\nRunning {name} (up to {seconds}s)")

                try:
                    result = function(
                        instance=instance,
                        deadline=stage_deadline,
                        **kwargs
                    )
                    consider_solution(result, name)

                except Exception as error:
                    print(f"  Error in {name}: {error}")

            # 1. Deterministic construction: 10 seconds
            run_stage(
                "Deterministic construction",
                10,
                deterministic_construct
            )

            # 2. Randomized construction: three seeds, 50 seconds each
            for seed in [11, 22, 33]:
                run_stage(
                    f"Randomized construction, seed {seed}",
                    50,
                    randomized_restarts,
                    alpha=TEST_RANDOMIZED_ALPHA,
                    attempts=RANDOMIZED_ATTEMPTS,
                    seed=seed
                )

            # 3. Beam Search: 80 seconds
            run_stage(
                "Beam Search",
                80,
                beam_search_construct,
                beam_width=TEST_BEAM_WIDTH,
                weight_factor=1.0,
                resource_penalty=1000.0
            )

            # 4. GRASP: three seeds, 30 seconds each
            for seed in [11, 22, 33]:
                run_stage(
                    f"GRASP, seed {seed}",
                    30,
                    grasp,
                    alpha=TEST_GRASP_ALPHA,
                    max_iterations=TEST_GRASP_ITERATIONS,
                    seed=seed
                )

            # 5. Local Search: 70 seconds
            if best_solution is not None:
                run_stage(
                    "Local Search",
                    70,
                    local_search,
                    initial_edges=best_solution["edges"],
                    neighborhood=TEST_LOCAL_NEIGHBORHOOD,
                    improvement=TEST_LOCAL_IMPROVEMENT,
                    max_iterations=1000
                )
            else:
                print(
                    "\nLocal Search skipped: "
                    "no feasible starting solution."
                )

            # 6. VND: 70 seconds
            if best_solution is not None:
                run_stage(
                    "VND",
                    70,
                    variable_neighborhood_descent,
                    initial_edges=best_solution["edges"],
                    neighborhoods=TEST_VND_ORDER
                )
            else:
                print(
                    "\nVND skipped: "
                    "no feasible starting solution."
                )

            # 7. Simulated Annealing: three seeds, 25 seconds each
            if best_solution is not None:
                for seed in [11, 22, 33]:
                    run_stage(
                        f"Simulated Annealing, seed {seed}",
                        25,
                        simulated_annealing,
                        initial_edges=best_solution["edges"],
                        initial_temperature=TEST_SA_TEMPERATURE,
                        cooling_rate=TEST_SA_COOLING_RATE,
                        iterations_per_temperature=(
                            TEST_SA_ITERATIONS_PER_TEMPERATURE
                        ),
                        max_levels=TEST_SA_MAX_LEVELS,
                        seed=seed
                    )
            else:
                print(
                    "\nSimulated Annealing skipped: "
                    "no feasible starting solution."
                )

            # Save the best feasible solution found
            elapsed = time.perf_counter() - competition_start

            if best_solution is not None:
                output_file = (
                    OUTPUT_DIR /
                    f"{instance_path.stem}_competition.txt"
                )

                write_solution(
                    instance_path,
                    best_solution["edges"],
                    output_file
                )

                print("\nCompetition solution saved.")
                print(f"Best objective: {best_objective}")
                print(f"Total runtime: {elapsed:.2f}s")
                print(f"File: {output_file}")

            else:
                print("\nNo feasible competition solution found.")
                print(f"Total runtime: {elapsed:.2f}s")

            if elapsed > INSTANCE_TIME_LIMIT:
                print(
                    "WARNING: Instance exceeded its time limit. "
                    "Check deadline handling."
                )

        except Exception as error:
            print(f"Error processing {instance_path.name}: {error}")

    print("\n======================================")
    print("COMPETITION RUN FINISHED")
    print("======================================")
    print(f"Solutions folder: {OUTPUT_DIR}")


# Main execution
def main():
    if RUN_MODE == "train":
        run_training_experiments()
    elif RUN_MODE == "test":
        run_test_experiments()
    elif RUN_MODE == "competition":
        run_competition_instances()
    else:
        raise ValueError("RUN_MODE must be 'train', 'test', or 'competition'.")


if __name__ == "__main__":
    main()
