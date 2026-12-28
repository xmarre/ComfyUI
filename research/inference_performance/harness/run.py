#!/usr/bin/env python3
"""Runs benchmark arms against real ComfyUI servers and records raw results.

Every arm starts its own server process, runs one cold prompt and then the warm
prompts, and stops that server. Rounds reverse the arm order to expose drift.
The runner refuses to start while another process uses the GPU above the
configured limits. It stops only the servers that it started.

The plan file format is described in README.md.
"""

import argparse
import asyncio
import json
import os
import pathlib
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid

import aiohttp

from workloads import FAMILIES

HERE = pathlib.Path(__file__).resolve().parent
QUERY = "timestamp,memory.used,utilization.gpu,power.draw,clocks.sm,clocks.mem,temperature.gpu"


def output_of(command, cwd=None):
    try:
        return subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        return "unavailable: {}".format(error)


def gpu_sample():
    line = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True).stdout.splitlines()[0]
    memory, utilization = line.split(",")
    return int(memory), int(utilization)


def check_idle(plan):
    samples = []
    for _ in range(5):
        samples.append(gpu_sample())
        time.sleep(0.5)
    memory = max(s[0] for s in samples)
    utilization = statistics.median(s[1] for s in samples)
    if memory > plan.get("max_idle_memory_mib", 6000) or utilization > plan.get("max_idle_utilization", 25):
        raise SystemExit("GPU is not idle: {} MiB used, {}% utilization".format(memory, utilization))
    return {"memory_mib": memory, "utilization": utilization}


class DeviceMonitor:
    """Polls device-level memory, which includes allocations that torch does not track."""

    def __init__(self, enabled):
        self.rows = []
        self.process = None
        if enabled:
            self.process = subprocess.Popen(["nvidia-smi", "--query-gpu=" + QUERY, "--format=csv,noheader,nounits", "-lms", "100"],
                                            stdout=subprocess.PIPE, text=True)
            self.thread = threading.Thread(target=self._read, daemon=True)
            self.thread.start()

    def _read(self):
        for line in self.process.stdout:
            self.rows.append((time.time(), [part.strip() for part in line.split(",")]))

    def window(self, start, end):
        rows = [row for stamp, row in self.rows if start <= stamp <= end]
        result = {"samples": len(rows)}
        for index, name in ((1, "memory_mib"), (2, "utilization"), (3, "power_w"), (4, "sm_mhz"), (6, "temperature_c")):
            values = []
            for row in rows:
                try:
                    values.append(float(row[index]))
                except (ValueError, IndexError):
                    pass
            if values:
                result[name] = {"max": max(values), "mean": statistics.fmean(values)}
        return result

    def close(self):
        if self.process is not None:
            self.process.terminate()
            self.process.wait()


def host_memory(pid):
    fields = {}
    try:
        for line in open("/proc/{}/status".format(pid)):
            if line.startswith(("VmRSS", "VmHWM", "VmSwap")):
                name, value = line.split(":")
                fields[name + "_mib"] = int(value.split()[0]) // 1024
    except OSError:
        pass
    return fields


async def wait_ready(session, base, process, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("server exited with code {}".format(process.returncode))
        try:
            async with session.get(base + "/system_stats") as response:
                if response.status == 200:
                    return await response.json()
        except aiohttp.ClientError:
            pass
        await asyncio.sleep(0.5)
    raise RuntimeError("server did not become ready")


async def run_prompt(session, base, graph, timeout):
    client = uuid.uuid4().hex
    nodes = []
    async with session.ws_connect(base + "/ws?clientId=" + client, max_msg_size=0) as socket:
        start_unix, start = time.time(), time.perf_counter()
        async with session.post(base + "/prompt", json={"prompt": graph, "client_id": client}) as response:
            body = await response.json()
            if response.status != 200:
                raise RuntimeError("prompt rejected: " + json.dumps(body))
        prompt_id = body["prompt_id"]
        current, current_start = None, start
        while True:
            message = await asyncio.wait_for(socket.receive(), timeout)
            if message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                raise RuntimeError("server connection closed")
            if message.type != aiohttp.WSMsgType.TEXT:
                continue
            event = json.loads(message.data)
            data = event.get("data", {})
            if data.get("prompt_id") != prompt_id:
                continue
            now = time.perf_counter()
            if event["type"] == "executing":
                if current is not None:
                    nodes.append({"node": current, "wall_s": now - current_start})
                current, current_start = data.get("node"), now
                if current is None:
                    break
            elif event["type"] in ("execution_error", "execution_interrupted"):
                raise RuntimeError("{}: {}".format(event["type"], json.dumps(data)[:4000]))
        wall = time.perf_counter() - start
    return {"prompt_wall_s": wall, "start_unix": start_unix, "end_unix": time.time(), "nodes": nodes}


async def run_arm(plan, arm_name, workload_name, round_index, directory, monitor):
    arm, workload = plan["arms"][arm_name], plan["workloads"][workload_name]
    tag = "{}--{}--r{}".format(workload_name, arm_name, round_index)
    work = directory / "servers" / tag
    for name in ("output", "temp", "user", "input"):
        (work / name).mkdir(parents=True, exist_ok=True)
    if workload.get("reference_image"):
        shutil.copy(directory / "input" / workload["reference_image"], work / "input")
    root = pathlib.Path(arm.get("root", plan["root"])).expanduser()
    port = plan.get("port", 8199)
    base = "http://127.0.0.1:{}".format(port)
    command = [plan.get("python", sys.executable), "main.py", "--listen", "127.0.0.1", "--port", str(port),
               "--disable-auto-launch", "--disable-all-custom-nodes", "--whitelist-custom-nodes", "perf_probe",
               "--output-directory", str(work / "output"), "--temp-directory", str(work / "temp"),
               "--input-directory", str(work / "input"), "--user-directory", str(work / "user"),
               "--database-url", "sqlite:///:memory:"]
    if plan.get("model_paths"):
        command += ["--extra-model-paths-config", str(pathlib.Path(plan["model_paths"]).expanduser())]
    command += plan.get("flags", []) + arm.get("flags", [])
    environment = dict(os.environ)
    for name in plan.get("unset_env", []):
        environment.pop(name, None)
    environment.update(plan.get("env", {}))
    environment.update(arm.get("env", {}))
    environment["PERF_PROBE_DIR"] = str(directory / "probe")

    probe_link = root / "custom_nodes" / "perf_probe"
    if not probe_link.exists():
        probe_link.symlink_to(HERE / "perf_probe")

    records = []
    log = open(work / "server.log", "w")
    process = subprocess.Popen(command, cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT)
    try:
        async with aiohttp.ClientSession() as session:
            launch = time.perf_counter()
            stats = await wait_ready(session, base, process, plan.get("start_timeout_s", 300))
            ready = time.perf_counter() - launch
            with open(work / "system_stats.json", "w") as handle:
                json.dump(stats, handle, indent=1)
            warm = workload.get("warm_runs", 3)
            for index in range(1 + warm + (1 if workload.get("profile_call", -1) >= 0 else 0)):
                kind = "cold" if index == 0 else "warm" if index <= warm else "profiled"
                seed = workload.get("seed", 42) + index
                label = "{}--{}{}".format(tag, kind, index)
                graph = FAMILIES[workload["family"]](
                    {**workload, **arm.get("workload_overrides", {})}, seed, label,
                    workload["profile_call"] if kind == "profiled" else -1)
                record = {"workload": workload_name, "arm": arm_name, "round": round_index, "kind": kind,
                          "index": index, "seed": seed, "label": label, "server_ready_s": ready}
                try:
                    record.update(await run_prompt(session, base, graph, plan.get("prompt_timeout_s", 1800)))
                    record["device"] = monitor.window(record["start_unix"], record["end_unix"])
                    record["host"] = host_memory(process.pid)
                    probe = directory / "probe" / (label + ".probe.json")
                    if probe.exists():
                        record["probe"] = json.loads(probe.read_text())
                except (RuntimeError, asyncio.TimeoutError, aiohttp.ClientError) as error:
                    record["error"] = "{}: {}".format(type(error).__name__, error)
                records.append(record)
                with open(directory / "raw.jsonl", "a") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(label, "ERROR " + record["error"][:300] if "error" in record else "{:.3f} s".format(record["prompt_wall_s"]), flush=True)
                if "error" in record:
                    break
    finally:
        process.terminate()
        try:
            process.wait(60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        log.close()
    return records


def environment_record(plan):
    python = plan.get("python", sys.executable)
    roots = {plan["root"]} | {arm["root"] for arm in plan["arms"].values() if "root" in arm}
    return {
        "platform": platform.platform(),
        "gpu": output_of(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current",
                          "--format=csv"]),
        "packages": output_of([python, "-m", "pip", "list", "--format=freeze"]).splitlines(),
        "roots": {root: {"commit": output_of(["git", "rev-parse", "HEAD"], pathlib.Path(root).expanduser()),
                         "status": output_of(["git", "status", "--porcelain", "--untracked-files=no"], pathlib.Path(root).expanduser())}
                  for root in roots},
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan")
    parser.add_argument("output")
    parser.add_argument("--workload", action="append", help="run only this workload; repeatable")
    parser.add_argument("--arm", action="append", help="run only this arm; repeatable")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--no-gpu", action="store_true", help="skip GPU checks and device polling")
    args = parser.parse_args()

    plan = json.loads(pathlib.Path(args.plan).read_text())
    directory = pathlib.Path(args.output).resolve()
    (directory / "probe").mkdir(parents=True, exist_ok=True)
    (directory / "plan.json").write_text(json.dumps(plan, indent=1))
    (directory / "environment.json").write_text(json.dumps(environment_record(plan), indent=1))
    workloads = args.workload or list(plan["workloads"])
    monitor = DeviceMonitor(not args.no_gpu)
    try:
        for workload in workloads:
            arms = args.arm or plan["workloads"][workload].get("arms") or list(plan["arms"])
            for index in range(args.rounds or plan.get("rounds", 2)):
                for arm in arms if index % 2 == 0 else reversed(arms):
                    if not args.no_gpu:
                        idle = check_idle(plan)
                        print("idle", idle, flush=True)
                    await run_arm(plan, arm, workload, index, directory, monitor)
    finally:
        monitor.close()


if __name__ == "__main__":
    asyncio.run(main())
