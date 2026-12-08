"""Generate IE’27 figures and tables from step-level logs."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PHASES = ("early", "mid", "final")
SCENARIOS = ("fault_free", "primary_contention", "standby_contention",
             "primary_crash", "standby_crash")
TITLES = ("Fault-free", "Primary contention", "Standby contention",
          "Primary crash", "Standby crash")
POLICIES = ("ppo", "ddqn", "threshold", "freshness", "always_standby")
NAMES = ("PPO", "Double DQN", "Threshold", "Freshness", "Always standby")
COLORS = ("#BB343B", "#2662A6", "#936600", "#19766B", "#70529E")
STYLES = ("-", "--", "-.", ":", (0, (5, 2, 1, 2)))
SUM_FIELDS = ("reference", "on_time", "deadline_misses", "unmatched_advisories",
              "routine_dropped", "worker_switches", "batch_delivered",
              "standby_steps", "fault_command")


def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def evaluate(summary, steps, settings):
    seeds = [str(seed) for seed in settings["seeds"]]
    expected = {(phase, scenario, policy, seed)
                for phase in PHASES for scenario in SCENARIOS
                for policy in POLICIES
                for seed in (seeds if policy in POLICIES[:2] else [""])}
    grouped = defaultdict(list)
    block_ids = set(range(len(settings["test_starts"])))
    length = settings["episode_steps"]
    for row in steps:
        grouped[key(row)].append(row)
    if set(grouped) != expected or (summary is not None and
            (len(summary) != len(expected) or {key(r) for r in summary} != expected)):
        raise ValueError("Incomplete or duplicate controller evaluations.")
    reference_rows = {}
    reported = {key(row): row for row in summary or []}
    aggregates = []
    checkpoints = {phase: (train, test) for phase, train, test in settings["phases"]}
    for identity in sorted(grouped):
        group = grouped[identity]
        row = dict(zip(("phase", "scenario", "policy", "seed"), identity))
        train_steps, test_steps = checkpoints[row["phase"]]
        expected_train = train_steps if row["policy"] in POLICIES[:2] else 0
        if any(int(item["train_steps"]) != expected_train for item in group):
            raise ValueError(f"Unexpected training budget for {identity}.")
        row["test_steps"] = test_steps
        coordinates = {(int(r["block"]), int(r["step"])) for r in group}
        if len(group) != int(row["test_steps"]) or len(group) != len(coordinates):
            raise ValueError(f"Step count mismatch for {key(row)}.")
        if coordinates != {(b, t) for b in block_ids for t in range(length)}:
            raise ValueError(f"Unexpected replay blocks for {key(row)}.")
        totals = Counter()
        coverage = Counter()
        for r in group:
            totals.update({f: int(r[f]) for f in SUM_FIELDS})
            coord = int(r["block"]), int(r["step"])
            source = r["timestamp"], r["co2_ppm"], r["reference_zones"]
            if reference_rows.setdefault(coord, source) != source:
                raise ValueError(f"Unmatched reference trace at {coord}.")
            coverage[coord[0]] += int(r["reference"])
            expected_crash = (r["scenario"].endswith("_crash")
                              and coord[1] == settings["crash_step_zero_based"])
            if int(r["fault_command"]) != int(expected_crash):
                raise ValueError(f"Unexpected crash command at {key(row)}, {coord}.")
        if reported and any(totals[f] != int(reported[identity][f])
                            for f in SUM_FIELDS):
            raise ValueError(f"Summary disagrees with step logs for {identity}.")
        row.update({field: totals[field] for field in SUM_FIELDS})
        aggregates.append(row)
        if [coverage[b] for b in sorted(block_ids)] != [
                item["total"] for item in settings["dataset"]["reference_coverage"]]:
            raise ValueError(f"Reference coverage mismatch for {key(row)}.")
    print(f"Verified {len(aggregates)} evaluations, {len(steps):,} test steps, "
          f"and {sum(item['total'] for item in settings['dataset']['reference_coverage'])} "
          "reference advisories per evaluation.")

    return aggregates

def key(row):
    return tuple(row[field] for field in ("phase", "scenario", "policy", "seed"))


def rate(rows, field, denominator):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    return [100 * sum(int(r[field]) for r in group) / total if total else math.nan
            for group in by_seed.values()
            for total in [sum(int(r[denominator]) for r in group)]]


def save(fig, output, name):
    fig.savefig(output / name)
    plt.close(fig)


def checkpoints(aggregates, settings, output):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.4), sharex=True, sharey=True)
    for i, (ax, scenario, title) in enumerate(zip(axes.flat, SCENARIOS[1:], TITLES[1:])):
        for j, (policy, color) in enumerate(zip(POLICIES, COLORS)):
            samples = [rate([r for r in aggregates if key(r)[:3] == (phase, scenario, policy)],
                            "on_time", "reference") for phase in PHASES]
            means = [mean(v) for v in samples]
            deviations = [stdev(v) if len(v) > 1 else 0 for v in samples]
            errors = deviations if policy in POLICIES[:2] else None
            ax.bar([k + (j-2)*.145 for k in range(3)], means, width=.138,
                   color=color, yerr=errors, capsize=2, error_kw={"linewidth":.75})
        ax.set(title=f"({chr(97+i)}) {title}", ylim=(0, 125), yticks=[0, 25, 50, 75, 100])
        ax.set_xticks(range(3), [f"{p.capitalize()}\n{n:,} steps" for p,n,_ in settings["phases"]])
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    fig.supylabel("On-time advisories (%)", x=.015, y=.59, fontsize=8)
    handles = [plt.Rectangle((0,0), 1, 1, color=c, label=n) for n,c in zip(NAMES,COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=5, edgecolor="black", framealpha=1)
    fig.subplots_adjust(left=.095, right=.985, top=.94, bottom=.23, hspace=.42, wspace=.18)
    save(fig, output, "fig02_advisory_checkpoints.pdf")


def event_example(steps, settings):
    groups = defaultdict(list)
    for r in steps:
        if r["phase"] == "final" and r["policy"] == "always_standby":
            groups[r["scenario"], r["policy"], int(r["block"])].append(r)
    start = settings["crash_step_zero_based"]
    end = settings["simulated_restart_step_zero_based"]
    candidates = []
    for block in range(len(settings["test_starts"])):
        rows = groups["primary_crash", "always_standby", block]
        for zone in range(len(settings["zones"])):
            times = [int(r["step"]) for r in rows if zone in json.loads(r["reference_zones"])]
            candidates.append((sum(start <= t < end for t in times),
                               len(times), -block, -zone))
    _, _, block, zone = max(candidates)
    print(f"Trace example: block {-block+1}, zone {settings['zones'][-zone]}.")
    return groups, -block, -zone


def fault_window_delivery(steps, settings, output):
    """Show advisory delivery using common scheduled windows for all policies."""
    cpu_start, cpu_stop = settings["contention_steps_zero_based"]
    crash_start = settings["crash_step_zero_based"]
    crash_stop = settings["simulated_restart_step_zero_based"]
    counts = defaultdict(Counter)
    for row in steps:
        if row["phase"] != "final" or row["scenario"] == "fault_free":
            continue
        start, stop = ((cpu_start, cpu_stop) if row["scenario"].endswith("_contention")
                       else (crash_start, crash_stop))
        if start <= int(row["step"]) < stop:
            counts[row["scenario"], row["policy"], row["seed"]].update(
                on_time=int(row["on_time"]), reference=int(row["reference"]))

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.35), sharex=True, sharey=True)
    for i, (ax, scenario, title) in enumerate(zip(axes.flat, SCENARIOS[1:], TITLES[1:])):
        for j, (policy, color) in enumerate(zip(POLICIES, COLORS)):
            outcomes = [c for (sc, kind, _), c in counts.items()
                        if (sc, kind) == (scenario, policy)]
            if not outcomes or any(c["reference"] == 0 for c in outcomes):
                raise ValueError(f"No fault-window reference events for {scenario}, {policy}.")
            scores = [100 * c["on_time"] / c["reference"] for c in outcomes]
            center = mean(scores)
            sd = stdev(scores) if len(scores) > 1 else None
            ax.bar(j, center, color=color, width=.63, yerr=sd, capsize=2.5,
                   error_kw={"linewidth":.8})
            matches = sum(c["on_time"] for c in outcomes)
            references = sum(c["reference"] for c in outcomes)
            ax.text(j, center + (sd or 0) + 3, f"{matches}/{references}",
                    ha="center", va="bottom", fontsize=7)
        ax.set(title=f"({chr(97+i)}) {title}", ylim=(0, 125),
               yticks=[0,25,50,75,100], xlim=(-.55,4.55), xticks=[])
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.supylabel("On-time advisories (%)", x=.02, y=.59, fontsize=8)
    handles = [plt.Rectangle((0,0),1,1,color=c,label=n) for n,c in zip(NAMES,COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=5, edgecolor="black", framealpha=1)
    fig.subplots_adjust(left=.10, right=.985, top=.92, bottom=.16, hspace=.36, wspace=.18)
    save(fig, output, "fig03_fault_window_advisory_delivery.pdf")


def worker_response(steps, settings, output, window):
    """Show crash response by learned seed and rolling routine traffic loss."""
    seeds = [str(seed) for seed in settings["seeds"]]
    episode_steps = settings["episode_steps"]
    worker = defaultdict(Counter)
    losses = defaultdict(Counter)
    for row in steps:
        if row["phase"] != "final" or row["scenario"] not in SCENARIOS[-2:]:
            continue
        t = int(row["step"])
        worker[row["scenario"], row["policy"], row["seed"], t].update(
            standby=int(row["standby_steps"]), rows=1)
        losses[row["scenario"], row["policy"], t].update(
            dropped=int(row["routine_dropped"]), rows=1)

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.95), sharex=True, sharey="row")
    crash = settings["crash_step_zero_based"]
    seed_styles = ("-", "--", ":")
    for col, scenario in enumerate(SCENARIOS[-2:]):
        top, bottom = axes[:, col]
        for policy, color in zip(POLICIES[:2], COLORS[:2]):
            for seed, style in zip(seeds, seed_styles):
                counts = [worker[scenario, policy, seed, t] for t in range(episode_steps)]
                top.step(range(episode_steps), [100*c["standby"]/c["rows"] for c in counts],
                         where="post", color=color, linestyle=style, linewidth=1.3)
        for policy, color, style in zip(POLICIES, COLORS, STYLES):
            counts = [losses[scenario, policy, t] for t in range(episode_steps)]
            values = []
            for t in range(episode_steps):
                chunk = counts[max(0, t-window+1):t+1]
                values.append(100 * sum(c["dropped"] for c in chunk)
                              / sum(c["rows"] for c in chunk))
            bottom.plot(values, color=color, linestyle=style, linewidth=1.3)
        top.set_title(f"({chr(97+col)}) {TITLES[-2+col]}")
        top.set(ylim=(-5,105), yticks=[0,25,50,75,100])
        bottom.set_xlabel("Replay step")
        for ax in (top, bottom):
            ax.axvline(crash, color=".4", linestyle=":", linewidth=.9, zorder=0)
            ax.set_xlim(0, episode_steps-1)
            ax.grid(axis="y", alpha=.2)
    axes[0,0].set_ylabel("Standby assignment (%)")
    axes[1,0].set_ylabel("Routine jobs dropped\nper 100 steps")
    controller_handles = [Line2D([],[], color=c, linestyle=style, label=n)
                          for c,style,n in zip(COLORS,STYLES,NAMES)]
    seed_handles = [Line2D([],[], color=".2", linestyle=style, label=f"Seed {seed}")
                    for seed,style in zip(seeds,seed_styles)]
    fig.legend(handles=seed_handles, loc="lower center", bbox_to_anchor=(.5,.094),
               ncol=3, title="Top row: learned controllers by seed", title_fontsize=7,
               fontsize=7, edgecolor="black", framealpha=1)
    fig.legend(handles=controller_handles, loc="lower center", bbox_to_anchor=(.5,.008),
               ncol=5, fontsize=7, edgecolor="black", framealpha=1)
    fig.text(.5,.19,f"Bottom row: trailing {window} steps",ha="center",fontsize=7)
    fig.subplots_adjust(left=.105,right=.985,top=.93,bottom=.30,hspace=.18,wspace=.19)
    save(fig, output, "fig04_worker_response_and_job_loss.pdf")


def co2_trace(groups, block, zone, settings, steps, output):
    scenario = "standby_crash"
    fig, (top, bottom) = plt.subplots(1, 2, figsize=(7.1, 2.55),
                                      gridspec_kw={"width_ratios": [1.35, 1]})
    rows = sorted(groups[scenario, "always_standby", block], key=lambda r: int(r["step"]))
    x = [int(r["step"]) for r in rows]
    ppm = [json.loads(r["co2_ppm"])[zone] for r in rows]
    reference = sum(zone in json.loads(r["reference_zones"]) for r in rows)
    top.plot(x, ppm, color="#27394d", lw=1.15, label="Measured CO$_2$")
    top.axhline(settings["threshold"], color="#936600", ls="--", lw=.9, label="Trigger")
    top.axvline(settings["crash_step_zero_based"], color=".35", ls=":", lw=.9, label="Crash command")
    top.set(xlabel="Replay step", ylabel="CO$_2$ (ppm)", title=f"(a) Block {block+1}, zone "
            f"{settings['zones'][zone].split('_')[1]}")
    handles, _ = top.get_legend_handles_labels()
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7,
               edgecolor="black", framealpha=1)
    top.grid(axis="y", alpha=.18)

    matches = defaultdict(Counter)
    for r in steps:
        if r["phase"] == "final" and r["scenario"] == scenario and int(r["block"]) == block:
            matches[r["policy"]][r["seed"]] += int(zone in json.loads(r["matched_zones"]))
    for j, (policy, color) in enumerate(zip(POLICIES, COLORS)):
        rates = [100 * n / reference for n in matches[policy].values()]
        center = mean(rates)
        error = stdev(rates) if len(rates) > 1 else None
        bottom.bar(j, center, color=color, yerr=error, capsize=3)
        bottom.text(j, center + (error or 0) + 2.5, f"{center:.1f}", ha="center", fontsize=7)
    bottom.set(ylim=(0, 125), yticks=[0, 25, 50, 75, 100],
               ylabel="On-time advisories (%)", title=f"(b) Standby crash · {reference} events")
    bottom.set_xticks(range(5), ("PPO", "DDQN", "Thresh.", "Fresh.", "Always\nstandby"), fontsize=7)
    bottom.grid(axis="y", alpha=.18)
    bottom.set_axisbelow(True)
    fig.subplots_adjust(left=.09, right=.99, top=.88, bottom=.31, wspace=.32)
    save(fig, output, "fig05_co2_advisory_example.pdf")


def tables(summary, settings, output):
    reference = sum(x["total"] for x in settings["dataset"]["reference_coverage"])
    slash = chr(92)
    def render(caption, label, spec, header, body):
        return "\n".join([r"\begin{table}[t]", r"\centering",
                          rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                          r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
                          rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\hline",
                          " & ".join(header) + " " + slash*2, r"\hline",
                          *[" & ".join(r) + " " + slash*2 for r in body],
                          r"\hline", r"\end{tabular}", r"\end{table}", ""])
    delivery, costs = [], []
    for policy,name in zip(POLICIES,NAMES):
        rows = [r for r in summary if r["phase"] == "final" and r["policy"] == policy]
        fault = [r for r in rows if r["scenario"] != "fault_free"]
        clear = [r for r in rows if r["scenario"] == "fault_free"]
        delivery.append([name, *[f"{mean(rate([r for r in rows if r['scenario']==sc], 'on_time','reference')):.1f}"
                                for sc in SCENARIOS]])
        costs.append([name, *[f"{mean(rate(pool, field, 'test_steps')):.1f}" for pool,field in
                              ((clear,"standby_steps"),(fault,"standby_steps"),
                               (fault,"worker_switches"),(fault,"routine_dropped"))]])
    (output / "table_final_delivery.tex").write_text(render(
        f"Final on-time advisory delivery (\\%). Each evaluation has {reference} reference advisories. "
        "P and S denote primary and standby. Learned results are means across three seeds.",
        "tab:final_delivery", "lrrrrr",
        ["Controller","Clear","CPU P","CPU S","Crash P","Crash S"],delivery), encoding="utf-8")
    (output / "table_worker_use.tex").write_text(render(
        "Final standby use (\\%) under fault-free and faulted operation. "
        "Switches and drops are per 100 steps across the four fault scenarios.",
        "tab:worker_use", "lrrrr", ["Controller","Clear","Faults","Switches","Drops"],costs), encoding="utf-8")
    for a,b in zip(delivery,costs):
        print(" | ".join(a + b[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=Path)
    parser.add_argument("--summary", type=Path,
                        help="Optional cross-check; defaults to summary.csv beside steps.csv.")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--output", type=Path, default=Path("charts"))
    parser.add_argument("--window", type=int, default=5, help="Trailing replay steps in line charts.")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be at least 1.")
    summary_path = args.summary or args.steps.with_name("summary.csv")
    summary = load_csv(summary_path) if args.summary or summary_path.exists() else None
    steps = load_csv(args.steps)
    settings = json.loads((args.settings or args.steps.with_name("settings.json")).read_text(encoding="utf-8-sig"))
    aggregates = evaluate(summary, steps, settings)
    matplotlib.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints(aggregates, settings, args.output)
    groups, block, zone = event_example(steps, settings)
    fault_window_delivery(steps, settings, args.output)
    worker_response(steps, settings, args.output, args.window)
    co2_trace(groups, block, zone, settings, steps, args.output)
    tables(aggregates, settings, args.output)


if __name__ == "__main__":
    main()
