
from pathlib import Path
import re
import ast
import pandas as pd
import matplotlib.pyplot as plt

# paths and settings
ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "results" / "logs"
PLOT_DIR = ROOT / "results" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = LOG_DIR / "train_all_results.csv"
TEST_FILE = LOG_DIR / "test_all_results.csv"
HISTORY_FILE = LOG_DIR / "test_all_histories.csv"

# load data
def load_csv(path):
    if not path.exists():
        return None
    return pd.read_csv(path, sep=None, engine="python")


def prepare_data(path):
    data = load_csv(path)
    if data is None or data.empty:
        return None

    required = {"instance", "instance_size", "algorithm", "status",
                "objective", "runtime"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")

    for col in ["instance_size", "objective", "runtime",
                "iterations", "evaluated_neighbors", "gap_percent"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data["feasible"] = data["status"].astype(str).str.lower().eq("feasible")
    data.loc[~data["feasible"], "objective"] = float("nan")
    return data


train = prepare_data(TRAIN_FILE)
test = prepare_data(TEST_FILE)

if test is None:
    raise FileNotFoundError(f"Test results not found. Expected: {TEST_FILE}")

if train is None:
    print("Warning: training results not found. Figures 5–7 may be incomplete.")

# algorithm families
def get_family(name):
    name = str(name).lower()
    if name.startswith("deterministic"):
        return "Deterministic"
    if name.startswith("randomized"):
        return "Randomized"
    if name.startswith("grasp"):
        return "GRASP"
    if name.startswith("beam"):
        return "Beam Search"
    if name.startswith("local"):
        return "Local Search"
    if name.startswith("vnd"):
        return "VND"
    if name.startswith("sa"):
        return "Simulated Annealing"
    return "Other"


def add_families(data):
    data = data.copy()
    data["family"] = data["algorithm"].apply(get_family)
    return data


test = add_families(test)
if train is not None:
    train = add_families(train)

# extract parameter values
def extract_parameter(text, name):
    match = re.search(rf"{re.escape(name)}\s*=\s*([0-9.]+)", str(text))
    return float(match.group(1)) if match else None


def add_parameters(data):
    data = data.copy()
    if "parameters" not in data.columns:
        data["parameters"] = ""

    for col, parameter in [
        ("alpha", "alpha"),
        ("beam_width", "beam_width"),
        ("cooling_rate", "cooling_rate")
    ]:
        data[col] = data["parameters"].apply(
            lambda x: extract_parameter(x, parameter)
        )
    return data


test = add_parameters(test)
if train is not None:
    train = add_parameters(train)

# calculate gaps if needed
def add_gaps(data):
    data = data.copy()
    best = data.groupby("instance")["objective"].min()
    data["best_found_objective"] = data["instance"].map(best)
    data["gap_to_best_found"] = (
        100 * (data["objective"] - data["best_found_objective"])
        / data["best_found_objective"].replace(0, float("nan"))
    )
    return data


test = add_gaps(test)
if train is not None:
    train = add_gaps(train)

# aggregate repeated runs within each instance first
def aggregate(data, category, metric, feasible_only=False):
    part = data.copy()
    if feasible_only:
        part = part[part["feasible"]]
    part = part.dropna(subset=[metric])
    if part.empty:
        return pd.DataFrame()

    per_instance = (
        part.groupby(["instance", "instance_size", category])[metric]
        .mean().reset_index()
    )
    return (
        per_instance.groupby(["instance_size", category])[metric]
        .agg(["mean", "std", "count"]).reset_index()
    )


def plot_lines(ax, data, category, metric, title, ylabel,
               feasible_only=False, log=False):
    summary = aggregate(data, category, metric, feasible_only)
    if summary.empty:
        ax.set_title(title + " (no data)")
        return

    for name in summary[category].dropna().unique():
        part = summary[summary[category] == name].sort_values("instance_size")
        ax.errorbar(
            part["instance_size"], part["mean"],
            yerr=part["std"].fillna(0),
            marker="o", capsize=3, label=str(name)
        )

    ax.set(title=title, xlabel="Instance size (n)", ylabel=ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


# summary tables
def make_summary(data, group_columns):
    rows = []
    for keys, group in data.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)

        feasible = group[group["feasible"]]
        objectives = feasible["objective"].dropna()
        runtimes = group["runtime"].dropna()

        row = dict(zip(group_columns, keys))
        row.update({
            "instances": group["instance"].nunique(),
            "runs": len(group),
            "feasible_runs": len(feasible),
            "success_rate_percent": round(
                100 * len(feasible) / len(group), 2
            ) if len(group) else None,
            "average_objective": objectives.mean(),
            "objective_std": objectives.std(),
            "average_runtime": runtimes.mean(),
            "runtime_std": runtimes.std(),
            "average_gap_percent": feasible["gap_to_best_found"].mean(),
            "average_iterations": group["iterations"].mean()
                if "iterations" in group else None,
            "average_evaluated_neighbors": group["evaluated_neighbors"].mean()
                if "evaluated_neighbors" in group else None
        })
        rows.append(row)
    return pd.DataFrame(rows)


make_summary(
    test, ["instance_size", "algorithm", "family"]
).to_csv(PLOT_DIR / "test_summary_by_algorithm_and_size.csv", index=False)

make_summary(
    test, ["instance_size", "family"]
).to_csv(PLOT_DIR / "test_summary_by_family_and_size.csv", index=False)

test.to_csv(PLOT_DIR / "test_results_with_gaps.csv", index=False)

effort = (
    test.groupby(["instance_size", "algorithm"])
    .agg(
        average_iterations=("iterations", "mean"),
        average_evaluated_neighbors=("evaluated_neighbors", "mean"),
        average_runtime=("runtime", "mean")
    ).reset_index()
)
effort.to_csv(PLOT_DIR / "test_iterations_and_neighbors.csv", index=False)

print(f"Test rows: {len(test)}")
print(f"Test instances: {test['instance'].nunique()}")
print(f"Feasible test runs: {test['feasible'].sum()}")

# best algorithm for each instance-size group
# Average repeated runs per instance first, so multiple seeds do not get extra weight.
per_instance = (
    test.groupby(["instance", "instance_size", "algorithm"])
    .agg(
        average_objective=("objective", "mean"),
        feasibility_rate=("feasible", "mean"),
        average_runtime=("runtime", "mean")
    ).reset_index()
)

algorithm_performance = (
    per_instance.groupby(["instance_size", "algorithm"])
    .agg(
        average_objective=("average_objective", "mean"),
        objective_std=("average_objective", "std"),
        feasibility_rate=("feasibility_rate", "mean"),
        average_runtime=("average_runtime", "mean"),
        instances_tested=("instance", "nunique")
    ).reset_index()
)

algorithm_performance["feasibility_rate_percent"] = (
    100 * algorithm_performance["feasibility_rate"]
)

algorithm_performance.to_csv(
    PLOT_DIR / "algorithm_performance_by_size.csv", index=False
)

winners = []
for size, group in algorithm_performance.groupby("instance_size"):
    feasible_group = group.dropna(subset=["average_objective"])
    best_quality = (
        feasible_group.loc[feasible_group["average_objective"].idxmin()]
        if not feasible_group.empty else None
    )
    best_feasibility = group.loc[group["feasibility_rate"].idxmax()]
    fastest = group.loc[group["average_runtime"].idxmin()]

    winners.append({
        "instance_size": size,
        "best_quality_algorithm": (
            best_quality["algorithm"] if best_quality is not None else "None"
        ),
        "best_average_objective": (
            best_quality["average_objective"] if best_quality is not None else None
        ),
        "best_quality_feasibility_percent": (
            best_quality["feasibility_rate_percent"]
            if best_quality is not None else None
        ),
        "best_feasibility_algorithm": best_feasibility["algorithm"],
        "highest_feasibility_percent": best_feasibility["feasibility_rate_percent"],
        "fastest_algorithm": fastest["algorithm"],
        "lowest_average_runtime": fastest["average_runtime"]
    })

best_by_size = pd.DataFrame(winners)
best_by_size.to_csv(PLOT_DIR / "best_algorithm_by_size.csv", index=False)

print("\nBest algorithms by instance size:")
print(best_by_size.to_string(index=False))

# best individual feasible solution for each algorithm and family
# This reports the best single run, not the average performance.
feasible_test = test[test["feasible"] & test["objective"].notna()].copy()

best_columns = [
    "algorithm", "family", "instance", "instance_size",
    "objective", "runtime"
]
for col in ["parameters", "seed"]:
    if col in feasible_test.columns:
        best_columns.append(col)

if not feasible_test.empty:
    best_algorithm = (
        feasible_test.loc[
            feasible_test.groupby("algorithm")["objective"].idxmin(),
            best_columns
        ].sort_values("algorithm")
    )
    best_algorithm.to_csv(
        PLOT_DIR / "best_solution_by_algorithm.csv", index=False
    )

    best_family = (
        feasible_test.loc[
            feasible_test.groupby("family")["objective"].idxmin(),
            best_columns
        ].sort_values("family")
    )
    best_family.to_csv(
        PLOT_DIR / "best_solution_by_family.csv", index=False
    )

    print("\nBest individual solution by algorithm:")
    print(best_algorithm.to_string(index=False))
else:
    print("No feasible test solutions available for best-solution tables.")

# figure 1: objective comparison across all seven families
fig, ax = plt.subplots(figsize=(11, 6))
plot_lines(
    ax, test, "family", "objective",
    "Objective quality across algorithm families",
    "Average feasible objective", True
)
save_plot("01_objective_all_algorithms.png")

# figure 2: runtime comparison across all seven families
fig, ax = plt.subplots(figsize=(11, 6))
plot_lines(
    ax, test, "family", "runtime",
    "Runtime comparison across algorithm families",
    "Average runtime (seconds)", False, True
)
save_plot("02_runtime_all_algorithms.png")

# figure 3: gap to best solution found on each instance
fig, ax = plt.subplots(figsize=(11, 6))
plot_lines(
    ax, test, "family", "gap_to_best_found",
    "Gap to best solution found",
    "Average gap (%)", True
)
save_plot("03_gap_comparison.png")

# figure 4: feasibility success rate
test["feasibility_numeric"] = test["feasible"].astype(float)
fig, ax = plt.subplots(figsize=(11, 6))
plot_lines(
    ax, test, "family", "feasibility_numeric",
    "Feasibility success rate",
    "Feasible runs (proportion)"
)
ax.set_ylim(0, 1)
ax.set_yticks([0, .2, .4, .6, .8, 1])
ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
save_plot("04_feasibility_comparison.png")

# figure 5: parameter sensitivity and construction comparison
def plot_parameter(ax, data, parameter, metric, title, ylabel,
                   feasible_only=False):
    part = data.copy()
    if feasible_only:
        part = part[part["feasible"]]
    part = part.dropna(subset=[parameter, metric])
    if part.empty:
        ax.set_title(title + " (no data)")
        return

    per_instance = (
        part.groupby(["instance", "instance_size", parameter])[metric]
        .mean().reset_index()
    )
    summary = (
        per_instance.groupby(["instance_size", parameter])[metric]
        .mean().reset_index()
    )

    for size in sorted(summary["instance_size"].dropna().unique()):
        values = summary[summary["instance_size"] == size].sort_values(parameter)
        ax.plot(
            values[parameter], values[metric],
            marker="o", label=f"n={int(size)}"
        )

    ax.set(title=title, xlabel=parameter, ylabel=ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


if train is not None:
    fig, axes = plt.subplots(4, 2, figsize=(14, 19))

    grasp_data = train[train["family"] == "GRASP"]
    beam_data = train[train["family"] == "Beam Search"]
    sa_data = train[train["family"] == "Simulated Annealing"]

    construction = train[
        train["family"].isin(["Deterministic", "Randomized", "GRASP"])
    ].copy()

    plot_parameter(
        axes[0, 0], grasp_data, "alpha", "objective",
        "GRASP alpha: solution quality", "Average objective", True
    )
    plot_parameter(
        axes[0, 1], grasp_data, "alpha", "runtime",
        "GRASP alpha: runtime", "Average runtime (seconds)"
    )
    plot_parameter(
        axes[1, 0], beam_data, "beam_width", "objective",
        "Beam width: solution quality", "Average objective", True
    )
    plot_parameter(
        axes[1, 1], beam_data, "beam_width", "runtime",
        "Beam width: runtime", "Average runtime (seconds)"
    )
    plot_parameter(
        axes[2, 0], sa_data, "cooling_rate", "objective",
        "SA cooling rate: solution quality", "Average objective", True
    )
    plot_parameter(
        axes[2, 1], sa_data, "cooling_rate", "runtime",
        "SA cooling rate: runtime", "Average runtime (seconds)"
    )

    construction["comparison"] = construction["family"]
    plot_parameter(
        axes[3, 0], construction, "comparison", "objective",
        "Deterministic vs randomized vs GRASP: quality",
        "Average objective", True
    )
    plot_parameter(
        axes[3, 1], construction, "comparison", "runtime",
        "Deterministic vs randomized vs GRASP: runtime",
        "Average runtime (seconds)"
    )

    save_plot("05_parameter_and_construction_comparisons.png")

    make_summary(
        construction, ["instance_size", "family"]
    ).to_csv(PLOT_DIR / "train_construction_comparison.csv", index=False)
else:
    print("Figure 5 skipped: training results unavailable.")

# figure 6: local search neighborhoods and step functions
if train is not None:
    local = train[train["family"] == "Local Search"].copy()

    if not local.empty:
        local["variant"] = local["algorithm"].str.replace(
            "local_", "", regex=False
        )
        fig, axes = plt.subplots(1, 3, figsize=(19, 6))

        for ax, metric, title, ylabel, feasible in [
            (axes[0], "objective", "Final objective",
             "Average objective", True),
            (axes[1], "runtime", "Runtime",
             "Average runtime (seconds)", False),
            (axes[2], "evaluated_neighbors", "Search effort",
             "Average evaluated neighbors", False)
        ]:
            plot_lines(ax, local, "variant", metric, title, ylabel, feasible)

        save_plot("06_local_search_comparison.png")
        make_summary(
            local, ["instance_size", "algorithm"]
        ).to_csv(PLOT_DIR / "train_local_search_comparison.csv", index=False)
    else:
        print("No Local Search training results found.")

# figure 7: VND neighborhood order comparison
if train is not None:
    vnd = train[train["family"] == "VND"].copy()

    if not vnd.empty:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        for ax, metric, title, ylabel, feasible in [
            (axes[0, 0], "objective", "VND final objective",
             "Average objective", True),
            (axes[0, 1], "runtime", "VND runtime",
             "Average runtime (seconds)", False),
            (axes[1, 0], "iterations", "VND iterations",
             "Average iterations", False),
            (axes[1, 1], "evaluated_neighbors", "VND evaluated neighbors",
             "Average evaluated neighbors", False)
        ]:
            plot_lines(ax, vnd, "algorithm", metric, title, ylabel, feasible)

        save_plot("07_vnd_neighborhood_order.png")
        make_summary(
            vnd, ["instance_size", "algorithm"]
        ).to_csv(PLOT_DIR / "train_vnd_comparison.csv", index=False)
    else:
        print("No VND training results found.")

# figure 8: objective and tightest resource slack over time
def parse_slack(value):
    if pd.isna(value):
        return None
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, (list, tuple)) and parsed:
            return min(float(x) for x in parsed)
        return float(parsed)
    except (ValueError, SyntaxError, TypeError):
        try:
            return float(value)
        except (ValueError, TypeError):
            return None


hist = load_csv(HISTORY_FILE)

if hist is not None and not hist.empty:
    objective_col = next(
        (c for c in ["best_objective", "objective"] if c in hist.columns),
        None
    )
    time_col = next(
        (c for c in ["runtime", "elapsed_time", "elapsed_seconds", "time"]
         if c in hist.columns),
        None
    )
    slack_col = next(
        (c for c in ["min_slack", "slack", "tightest_slack"]
         if c in hist.columns),
        None
    )

    if objective_col and "algorithm" in hist.columns:
        if time_col is None:
            time_col = "iteration"
            if time_col not in hist.columns:
                print("History has no time or iteration column.")
                time_col = None

        if time_col:
            hist[time_col] = pd.to_numeric(hist[time_col], errors="coerce")
            hist[objective_col] = pd.to_numeric(
                hist[objective_col], errors="coerce"
            )

            if slack_col:
                hist["plot_min_slack"] = hist[slack_col].apply(parse_slack)

            # select one representative instance to avoid mixing timelines
            counts = hist.groupby("instance")["algorithm"].nunique()
            representative = counts.idxmax()
            hist = hist[hist["instance"] == representative].copy()

            fig, axes = plt.subplots(1, 2, figsize=(15, 6))

            for algorithm, part in hist.groupby("algorithm"):
                part = part.dropna(subset=[time_col, objective_col])
                part = part.sort_values(time_col)
                if not part.empty:
                    axes[0].plot(
                        part[time_col], part[objective_col],
                        marker=".", label=algorithm
                    )

            axes[0].set(
                title=f"Objective over time: {representative}",
                xlabel="Runtime (seconds)" if time_col != "iteration"
                else "Iteration",
                ylabel="Best objective"
            )
            axes[0].grid(True, alpha=0.3)
            axes[0].legend(fontsize=7)

            if slack_col:
                for algorithm, part in hist.groupby("algorithm"):
                    part = part.dropna(
                        subset=[time_col, "plot_min_slack"]
                    ).sort_values(time_col)
                    if not part.empty:
                        axes[1].plot(
                            part[time_col], part["plot_min_slack"],
                            marker=".", label=algorithm
                        )

                axes[1].set(
                    title=f"Tightest resource slack: {representative}",
                    xlabel="Runtime (seconds)" if time_col != "iteration"
                    else "Iteration",
                    ylabel="Minimum resource slack"
                )
                axes[1].grid(True, alpha=0.3)
                axes[1].legend(fontsize=7)
            else:
                axes[1].text(
                    .5, .5, "No resource slack data",
                    ha="center", va="center",
                    transform=axes[1].transAxes
                )
                axes[1].set_axis_off()

            save_plot("08_objective_and_slack_over_time.png")
    else:
        print("History CSV is missing objective or algorithm columns.")
else:
    print("Test history file not found or empty; figure 8 skipped.")

# figure 9: best solution-quality algorithm for each instance size
if not best_by_size.empty:
    plot_data = best_by_size.dropna(
        subset=["best_average_objective"]
    ).copy()

    if not plot_data.empty:
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(
            plot_data["instance_size"],
            plot_data["best_average_objective"],
            marker="o"
        )

        for _, row in plot_data.iterrows():
            ax.annotate(
                str(row["best_quality_algorithm"]),
                (row["instance_size"], row["best_average_objective"]),
                xytext=(5, 7), textcoords="offset points",
                fontsize=8
            )

        ax.set(
            title="Best algorithm by instance size",
            xlabel="Instance size (n)",
            ylabel="Lowest average feasible objective"
        )
        ax.grid(True, alpha=0.3)
        save_plot("09_best_algorithm_by_size.png")

# final output
print("\nAnalysis finished.")
print(f"Test results: {TEST_FILE}")
print(f"Training results: {TRAIN_FILE}")
print(f"Plots and tables saved in: {PLOT_DIR}")

for path in sorted(PLOT_DIR.iterdir()):
    print(path.name)
