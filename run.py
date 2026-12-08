"""Train in trace replay and evaluate all controllers over Docker MQTT."""
import argparse
import csv
import json
import math
import queue
import socket
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

from agents import Agent

PHASES = (("early", 800, 800), ("mid", 1600, 800), ("final", 3200, 800))
ZONES = [f"zone_{zone}_co2" for zone in ("022", "028", "033", "040", "044", "045")]
SEEDS = (11, 25, 125)
SCENARIOS = {
    "fault_free": (None, None),
    "primary_contention": ("cpu", "primary"),
    "standby_contention": ("cpu", "standby"),
    "primary_crash": ("crash", "primary"),
    "standby_crash": ("crash", "standby"),
}
CPU_LEVELS = (0.018, 0.026, 0.034)
RECOVERY_COOLDOWN = 5
ROUTINE = 10
BLOCK = 100
TEST_BLOCKS = 8
FRESHNESS_LIMIT = 5
CPU_WINDOW = (35, 65)
CRASH_STEP = 40
SIMULATED_RESTART = 55
REWARD = {"on_time": 2.0, "deadline_misses": -2.0, "batch_delivered": 0.4,
          "staleness": -0.25, "routine_dropped": -0.025, "worker_switches": -0.15}


def read_trace(path):
    records = {}
    formats = ("%Y/%m/%d %H:%M", "%Y/%m/%d %H:%M:%S")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        absent = set(["date", *ZONES]) - set(reader.fieldnames or [])
        if absent:
            raise ValueError(f"Missing CSV columns: {sorted(absent)}")
        for line, row in enumerate(reader, 2):
            stamp = (row["date"] or "").strip()
            try:
                dt = datetime.fromisoformat(stamp)
            except ValueError:
                try:
                    dt = datetime.strptime(stamp, formats[1 if stamp.count(":") == 2 else 0])
                except ValueError as error:
                    raise ValueError(f"Invalid date at CSV line {line}: {stamp!r}") from error
            if dt in records:
                continue  # Retain the first measurement for a duplicate timestamp.
            values = []
            for zone in ZONES:
                try:
                    value = float(row[zone])
                except (TypeError, ValueError):
                    value = None
                values.append(value if value is not None and math.isfinite(value) and value > 0 else None)
            records[dt] = values
    if len(records) < 3000:
        raise ValueError("Need at least 3,000 distinct timestamps for the study.")
    return sorted(records.items())


def blocks(trace):
    group = []
    for stamp, readings in trace:
        if group and (stamp - group[-1][0]).total_seconds() != 60:
            group.clear()
        group.append((stamp, readings))
        if len(group) == BLOCK:
            yield group
            group = []


def prepare(path, explicit_threshold):
    data = read_trace(path)
    split = int(len(data) * 0.70)
    test_start = int(len(data) * 0.85)
    train = list(blocks(data[:split]))
    test = list(blocks(data[test_start:]))
    if not train or len(test) < TEST_BLOCKS:
        raise ValueError("Insufficient contiguous one-minute blocks in training or test split.")
    if explicit_threshold is None:
        values = [v for _, row in data[:split] for v in row if v is not None]
        if not values:
            raise ValueError("No usable CO2 measurements for the threshold.")
        threshold = float(np.quantile(values, 0.90))
    else:
        threshold = explicit_threshold
    coverage = [event_coverage(block, threshold) for block in test]
    fault_rich = [i for i, item in enumerate(coverage) if item["nominal_crash_window"]]
    other_active = [i for i, item in enumerate(coverage)
                    if item["total"] and not item["nominal_crash_window"]]
    quiet = [i for i, item in enumerate(coverage) if not item["total"]]
    if len(fault_rich) < 2 or len(fault_rich) + len(other_active) < 6 or len(quiet) < 2:
        raise ValueError("Held-out split needs six event-bearing blocks, including two "
                         "with reference events near the crash, plus two quiet blocks.")
    active = spaced(fault_rich, min(6, len(fault_rich)))
    active += spaced(other_active, 6 - len(active))
    indices = sorted(active + spaced(quiet, 2))
    chosen = [test[i] for i in indices]
    return train, chosen, threshold, {"train_rows": split, "reserved_rows": test_start - split,
                                     "test_rows": len(data) - test_start,
                                     "selected_block_indices": indices,
                                     "reference_coverage": [coverage[i] for i in indices]}


def spaced(indices, count):
    if count == 0:
        return []
    return [indices[i] for i in np.linspace(0, len(indices) - 1, count, dtype=int)]


def event_coverage(block, threshold):
    scorer = Advisories(threshold)
    counts = [len(scorer.update(values)) for _, values in block]
    return {"total": sum(counts), "contention_window": sum(counts[slice(*CPU_WINDOW)]),
            "nominal_crash_window": sum(counts[CRASH_STEP:SIMULATED_RESTART])}



class Advisories:
    def __init__(self, threshold):
        self.threshold = threshold
        self.previous_high = [False] * len(ZONES)
        self.active = [False] * len(ZONES)

    def update(self, readings):
        events = set()
        for i, value in enumerate(readings):
            if value is None:
                self.previous_high[i] = False
                continue
            high = value >= self.threshold
            if high and self.previous_high[i] and not self.active[i]:
                events.add(i)
                self.active[i] = True
            if not high:
                self.active[i] = False
            self.previous_high[i] = high
        return events


def disable_nagle(client, userdata, sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class Transport:
    def __init__(self):
        self.messages = queue.Queue()
        self.heartbeats = {}
        self.boot_ids = {}
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=f"runner-{uuid.uuid4().hex[:8]}")
        self.client.on_socket_open = disable_nagle
        self.client.on_connect = self.connected
        self.client.on_message = self.received
        self.client.connect("mqtt")
        self.client.loop_start()
        self.wait_ready()

    def wait_ready(self):
        until = time.monotonic() + 15
        while not self.healthy("primary") or not self.healthy("standby"):
            if time.monotonic() >= until:
                self.close()
                raise RuntimeError("MQTT workers did not become ready.")
            time.sleep(0.05)

    def connected(self, client, userdata, flags, reason, properties):
        if reason == 0:
            client.subscribe([("ie/acks", 1), ("ie/heartbeat/+", 0)])

    def received(self, client, userdata, message):
        if message.topic == "ie/acks":
            self.messages.put(json.loads(message.payload))
        else:
            worker = message.topic.rsplit("/", 1)[-1]
            self.boot_ids[worker] = message.payload.decode()
            self.heartbeats[worker] = time.monotonic()

    def healthy(self, worker):
        return time.monotonic() - self.heartbeats.get(worker, -1e9) < 0.35

    def crash(self, worker):
        previous = self.boot_ids[worker]
        self.client.publish(f"ie/jobs/{worker}", '{"type":"crash"}', qos=1)
        return previous

    def verify_restart(self, worker, previous):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.boot_ids.get(worker) != previous and self.healthy(worker):
                return
            time.sleep(0.05)
        raise RuntimeError(f"No new worker process observed after crash command: {worker}")

    def send(self, worker, readings, routine, extra_work, deadline):
        job_id = uuid.uuid4().hex
        payload = {"type": "work", "id": job_id, "readings": readings,
                   "routine": list(range(routine)), "extra_cpu_seconds": extra_work}
        self.client.publish(f"ie/jobs/{worker}", json.dumps(payload), qos=1)
        while time.monotonic() < deadline:
            try:
                reply = self.messages.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if reply["id"] == job_id and time.monotonic() <= deadline:
                return reply["readings"]
        return None

    def close(self):
        self.client.disconnect()
        self.client.loop_stop()


class Episode:
    def __init__(self, rows, scenario, threshold, tick, cpu_extra, transport=None):
        self.rows, self.tick, self.transport = rows, tick, transport
        self.fault, self.target = SCENARIOS[scenario]
        self.cpu_extra = cpu_extra
        self.previous_boot = None
        self.reference = Advisories(threshold)
        self.observed = Advisories(threshold)
        self.position, self.mode, self.age = 0, 0, 0
        self.last_ok, self.last_ratio = True, 0.0
        self.cooldown = [0, 0]

    def state(self):
        if self.transport:
            primary = self.transport.healthy("primary")
            standby = self.transport.healthy("standby")
        else:
            crash_visible = (self.fault == "crash"
                             and CRASH_STEP + 4 <= self.position < SIMULATED_RESTART)
            primary = not (crash_visible and self.target == "primary")
            standby = not (crash_visible and self.target == "standby")
        return np.array([min(self.age / FRESHNESS_LIMIT, 1), float(primary),
                         float(standby), float(self.last_ok), min(self.last_ratio, 1),
                         float(self.mode >= 2), float(self.mode % 2),
                         self.cooldown[0] / RECOVERY_COOLDOWN,
                         self.cooldown[1] / RECOVERY_COOLDOWN])

    def verify_fault(self):
        if self.fault == "crash":
            self.transport.verify_restart(self.target, self.previous_boot)

    def step(self, action):
        stamp, readings = self.rows[self.position]
        standby = action >= 2
        worker = "standby" if standby else "primary"
        routine = 2 if action % 2 else ROUTINE
        affected = worker == self.target
        cpu_active = self.fault == "cpu" and CPU_WINDOW[0] <= self.position < CPU_WINDOW[1]
        extra = self.cpu_extra if affected and cpu_active else 0.0
        crash_command = self.fault == "crash" and self.position == CRASH_STEP
        switched = int(self.position > 0 and standby != (self.mode >= 2))
        started = time.monotonic()
        if self.transport:
            if crash_command:
                self.previous_boot = self.transport.crash(self.target)
            delivered = self.transport.send(worker, readings, routine, extra,
                                            started + self.tick * 0.8)
            self.last_ratio = (time.monotonic() - started) / self.tick
            time.sleep(max(0, started + self.tick - time.monotonic()))
        else:
            work = 0.002 + routine * 0.001 + extra
            self.last_ratio = (0.005 + work * 2) / self.tick
            down = (affected and self.fault == "crash"
                    and CRASH_STEP <= self.position < SIMULATED_RESTART)
            delivered = None if down or self.last_ratio > 0.8 else readings
        self.last_ok = delivered is not None
        self.cooldown = [max(0, value - 1) for value in self.cooldown]
        if not self.last_ok:
            self.cooldown[int(standby)] = RECOVERY_COOLDOWN
        self.age = 0 if self.last_ok else self.age + 1
        expected = self.reference.update(readings)
        actual = self.observed.update(delivered if self.last_ok else [None] * len(ZONES))
        on_time = len(expected & actual)
        missed = len(expected - actual)
        false = len(actual - expected)
        dropped = ROUTINE - (routine if self.last_ok else 0)
        terms = {"on_time": on_time, "deadline_misses": missed,
                 "batch_delivered": int(self.last_ok),
                 "staleness": min(self.age, FRESHNESS_LIMIT),
                 "routine_dropped": dropped, "worker_switches": switched}
        reward = sum(REWARD[key] * value for key, value in terms.items())
        self.position += 1
        self.mode = action
        return reward, {"timestamp": stamp.isoformat(), "worker": worker, "action": action,
                        "reference": len(expected), "on_time": on_time,
                        "co2_ppm": json.dumps(readings, separators=(",", ":")),
                        "reference_zones": json.dumps(sorted(expected)),
                        "matched_zones": json.dumps(sorted(expected & actual)),
                        "deadline_misses": missed, "unmatched_advisories": false,
                        "routine_dropped": dropped, "worker_switches": switched,
                        "batch_delivered": int(self.last_ok), "reward": reward,
                        "ack_delay_ms": self.last_ratio * self.tick * 1000 if self.last_ok else "",
                        "age_steps": self.age, "routine_dispatched": routine,
                        "fault_command": int(crash_command),
                        "standby_steps": int(standby),
                        "fault_target": self.target or "",
                        "extra_cpu_ms": extra * 1000,
                        "step": self.position - 1}


def baseline(kind, state):
    if kind == "always_standby":
        return 2
    age, primary_healthy, standby_healthy, ok, latency, _, _, primary_wait, standby_wait = state
    if kind == "threshold":
        switch = not primary_healthy and standby_healthy
        throttle = not ok or latency >= 0.65
    else:
        switch = (standby_healthy and (not primary_healthy or
                  (primary_wait > 0 and standby_wait == 0)))
        throttle = age >= 0.2 or latency >= 0.45
    return 2 * int(switch) + int(throttle)


def train_agent(agent, blocks, steps, threshold, tick, seed):
    rng = np.random.default_rng(seed)
    remaining = steps
    scenario_order = iter(())
    while remaining:
        scenario = next(scenario_order, None)
        if scenario is None:
            scenario_order = iter(rng.permutation(list(SCENARIOS)))
            scenario = next(scenario_order)
        episode = Episode(blocks[int(rng.integers(len(blocks)))], scenario,
                          threshold, tick, float(rng.choice(CPU_LEVELS)))
        length = min(BLOCK, remaining)
        for i in range(length):
            state = episode.state()
            action, probability, value = agent.action(state, training=True)
            reward, _ = episode.step(action)
            agent.learn((state, action, reward, episode.state(), i + 1 == length,
                         probability, value))
        remaining -= length
    agent.finish_rollout()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("/dataset/Bldg59_clean data/zone_co2.csv"))
    parser.add_argument("--output", type=Path, default=Path("/results"))
    parser.add_argument("--tick", type=float, default=0.08)
    parser.add_argument("--threshold", type=float, help="Fixed CO2 advisory threshold")
    args = parser.parse_args()
    if not 0.04 <= args.tick <= 0.20:
        parser.error("--tick must be between 0.04 and 0.20 seconds")
    if args.threshold is not None and not math.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    train, test, threshold, dataset = prepare(args.csv, args.threshold)
    output = args.output / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    meta = {"dataset": dataset, "source": str(args.csv), "zones": ZONES, "threshold": threshold,
            "seeds": SEEDS, "phases": PHASES, "tick_seconds": args.tick,
            "advisory_deadline_seconds": args.tick * 0.8, "reward_weights": REWARD,
            "freshness_limit_steps": FRESHNESS_LIMIT, "normal_routine_jobs": ROUTINE,
            "reduced_routine_jobs": 2, "episode_steps": BLOCK,
            "contention_steps_zero_based": list(CPU_WINDOW), "crash_step_zero_based": CRASH_STEP,
            "simulated_restart_step_zero_based": SIMULATED_RESTART,
            "scenarios": SCENARIOS, "extra_cpu_seconds_by_block_cycle": CPU_LEVELS,
            "test_starts": [b[0][0].isoformat() for b in test]}
    (output / "settings.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    agents = {(kind, seed): Agent(kind, seed) for kind in ("ppo", "ddqn") for seed in SEEDS}
    policies = {**agents, ("threshold", None): None, ("freshness", None): None, ("always_standby", None): None}
    transport = Transport()
    previous = 0
    try:
        with (output / "steps.csv").open("w", newline="") as steps, (output / "summary.csv").open("w", newline="") as summary:
            step_writer, summary_writer = None, None
            for phase, target, test_steps in PHASES:
                for (kind, seed), agent in agents.items():
                    train_agent(agent, train, target - previous, threshold, args.tick, seed + previous)
                    agent.save(output / f"{phase}_{kind}_{seed}.npz")
                    print(f"Trained {phase} {kind} seed={seed} steps={agent.steps} "
                          f"Adam updates={agent.network.updates}", flush=True)
                for (kind, seed), agent in policies.items():
                    for scenario in SCENARIOS:
                        totals = Counter()
                        started = time.monotonic()
                        context = {"phase": phase, "policy": kind, "seed": seed,
                                   "scenario": scenario, "train_steps": target if agent else 0}
                        for block_index, rows in enumerate(test[:math.ceil(test_steps / BLOCK)]):
                            rows = rows[:min(BLOCK, test_steps - block_index * BLOCK)]
                            # Let a restarted worker reconnect and any prior jobs drain.
                            transport.wait_ready()
                            time.sleep(0.25)
                            episode = Episode(rows, scenario, threshold, args.tick,
                                              CPU_LEVELS[block_index % len(CPU_LEVELS)], transport)
                            for _ in rows:
                                state = episode.state()
                                action = agent.action(state)[0] if agent else baseline(kind, state)
                                _, result = episode.step(action)
                                record = {**context, "block": block_index, **result}
                                if step_writer is None:
                                    step_writer = csv.DictWriter(steps, fieldnames=record.keys())
                                    step_writer.writeheader()
                                step_writer.writerow(record)
                                totals.update({key: value for key, value in result.items()
                                               if key in ("reference", "on_time", "deadline_misses",
                                                          "unmatched_advisories", "routine_dropped",
                                                          "worker_switches", "batch_delivered",
                                                          "standby_steps", "fault_command", "reward")})
                            episode.verify_fault()
                        rate = totals["on_time"] / totals["reference"] if totals["reference"] else ""
                        row = {**context, "test_steps": test_steps, **totals,
                               "on_time_fraction": rate, "elapsed_seconds": time.monotonic() - started}
                        if summary_writer is None:
                            summary_writer = csv.DictWriter(summary, fieldnames=row.keys())
                            summary_writer.writeheader()
                        summary_writer.writerow(row)
                        steps.flush()
                        summary.flush()
                        print(phase, kind, seed, scenario, f"on-time={totals['on_time']}/{totals['reference']}",
                              f"{row['elapsed_seconds']:.1f}s", flush=True)
                previous = target
    finally:
        transport.close()
    print(f"Completed. Results: {output}")


if __name__ == "__main__":
    main()
