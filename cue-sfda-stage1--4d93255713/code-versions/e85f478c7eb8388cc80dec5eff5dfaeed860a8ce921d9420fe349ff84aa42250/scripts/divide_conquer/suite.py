"""Durable local two-GPU scheduler. All status and logs survive the invoking shell."""

import fcntl
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from common import OUT, ROOT, NAMES, CACHE, SUMMARY, read, write

ORDER = "D2 D3 pair D5 D0 D1 D2a D2b uniform gate D4 capacity D6".split()
AUDIT = OUT / "audit"
SCRIPT = "scripts/run_divide_conquer_suite.sh"
STATE = OUT / "suite_status.json"
LOG = SUMMARY / "FAILURE_LOG.md"


def available():
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    ram = int(
        next(
            line.split()[1]
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
    )
    if ram < 12 * 1024**2 or shutil.disk_usage(OUT).free < 4 * 1024**3:
        return []
    return [
        i
        for i, mb, u in [map(int, x.split(",")) for x in raw.splitlines()]
        if mb >= 9700 and u < 60
    ]


def failure(msg):
    with LOG.open("a") as f:
        f.write(f"\n- {time.ctime()} {msg}\n")
    print(time.ctime(), msg, flush=True)


def alive(pid, token):
    try:
        return (
            token
            in Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        )
    except (FileNotFoundError, ProcessLookupError):
        return False


def publish(phase, live, done, pending, failed):
    data = dict(
        time=time.ctime(),
        pid=os.getpid(),
        phase=phase,
        completed=done,
        running=live,
        remaining=pending,
        failures=failed,
        repairs=(SUMMARY / "BUGFIX_LOG.md").read_text(),
        log=str(LOG),
        order=ORDER,
        cache_cases=len(list(CACHE.glob("???.npz"))),
    )
    write(STATE, data)
    write(
        ROOT / "DIVIDE_CONQUER_PROGRESS.md",
        f"""# 分治实验进度

{data["time"]} · {phase} · runner PID {os.getpid()} · 缓存 {data["cache_cases"]}/145

已完成 {", ".join(done)}

正在运行
{chr(10).join("- " + str(x) for x in live)}

后续顺序 {", ".join(pending)}

失败 {failed}。详见 outputs/divide_conquer/summary/FAILURE_LOG.md。

{data["repairs"]}
""",
    )


def launch(task, args, gpu, log):
    cmd = [SCRIPT, task, *map(str, args)]
    with log.open("a") as f:
        print(time.ctime(), gpu, " ".join(cmd), file=f, flush=True)
        return subprocess.Popen(
            cmd,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )


def prepare():
    while True:
        running = []
        for gpu in (0, 1):
            pidfile = AUDIT / f"views{gpu}.pid"
            if pidfile.exists() and alive(
                int(pidfile.read_text()), f"views.py {gpu} 2"
            ):
                running.append(
                    dict(pid=int(pidfile.read_text()), gpu=gpu, task="views")
                )
        if not running:
            break
        publish("views", running, ["initial audit", "unit tests"], ORDER, [])
        time.sleep(10)
    for rank in (0, 1):
        if any(not (CACHE / f"{j:03}.json").exists() for j in range(rank, 145, 2)):
            run_sync("views", [rank, 2])
    run_sync("protocol", [])
    if not (AUDIT / "smoke.json").exists():
        run_sync("smoke", [])


def run_sync(name, args):
    for attempt in range(2):
        gpu = ""
        if name in ("views", "smoke"):
            while not (idle := available()):
                time.sleep(20)
            gpu = idle[0]
        p = launch(name, args, gpu, AUDIT / f"{name}.log")
        publish(
            name,
            [dict(pid=p.pid, gpu=gpu, task=name)],
            ["initial audit", "unit tests"],
            ORDER,
            [],
        )
        if p.wait() == 0:
            return
        failure(
            f"{name} attempt {attempt + 1} exited {p.returncode}, see audit/{name}.log"
        )
    raise RuntimeError(name)


def directory(k):
    return OUT / NAMES[k]


def update(k, phase, **kw):
    write(directory(k) / "status.json", dict(phase=phase, time=time.ctime(), **kw))


def schedule():
    done = []
    jobs = {}
    failed = []
    attempts = {}
    pending = ORDER.copy()
    for k in ORDER:
        d = directory(k)
        status = read(d / "status.json")
        if (
            status["phase"] == "completed"
            and (d / "best_observed_checkpoint.json").exists()
        ):
            done.append(k)
            pending.remove(k)
        elif status.get("pid") and alive(status["pid"], f"{status['phase']}.py {k}"):
            jobs[k] = (None, status["phase"], status["gpu"], status["pid"])
            pending.remove(k)
    while jobs or pending:
        for k, (p, task, gpu, pid) in list(jobs.items()):
            if p is None:
                if alive(pid, f"{task}.py {k}"):
                    continue
                ret = (
                    0
                    if (
                        directory(k)
                        / dict(
                            train="training_summary.json",
                            infer="inference.json",
                            score="best_observed_checkpoint.json",
                        )[task]
                    ).exists()
                    else 1
                )
            else:
                ret = p.poll()
            if ret is None:
                continue
            del jobs[k]
            if ret:
                msg = f"{k} {task} pid={pid} exited {ret}, see {NAMES[k]}/training.log"
                failure(msg)
                if attempts.get((k, task), 1) >= 2:
                    failed.append(k)
                    update(k, "failed", reason=msg)
                    continue
            if task == "score" and not ret:
                done.append(k)
                update(k, "completed", iteration=600, checkpoint="checkpoints/0600.pt")
            else:
                pending.insert(0, k)
        free = [g for g in available() if g not in [x[2] for x in jobs.values()]]
        for k in pending.copy():
            if k == "D6" and not {"D2", "D3", "D5"} <= set(done):
                if set(failed) & {"D2", "D3", "D5"}:
                    pending.remove(k)
                    failed.append(k)
                    update(k, "dependency_failed")
                continue
            d = directory(k)
            task = (
                "train"
                if not (d / "training_summary.json").exists()
                else ("infer" if not (d / "inference.json").exists() else "score")
            )
            if task == "score":
                if any(x[1] == "score" for x in jobs.values()):
                    continue
                gpu = ""
            elif free:
                gpu = free.pop(0)
            else:
                continue
            if not (d / "git_commit.txt").exists():
                write(
                    d / "git_commit.txt",
                    subprocess.check_output(["git", "rev-parse", "HEAD"], text=True),
                )
            with (d / "command.txt").open("a") as f:
                f.write(f"CUDA_VISIBLE_DEVICES={gpu} {SCRIPT} {task} {k}\n")
            p = launch(task, [k], gpu, d / "training.log")
            attempts[k, task] = attempts.get((k, task), 0) + 1
            jobs[k] = (p, task, gpu, p.pid)
            pending.remove(k)
            update(k, task, pid=p.pid, gpu=gpu, attempt=attempts[k, task])
            print(time.ctime(), k, task, p.pid, gpu, flush=True)
        live = []
        for k, (_, task, gpu, pid) in jobs.items():
            h = directory(k) / "heartbeat.json"
            row = read(h) if h.exists() else {}
            if row.get("pid") != pid:
                row = {}
            row.update(arm=k, phase=task, gpu=gpu, pid=pid)
            live.append(row)
        publish("experiments", live, done, pending, failed)
        if jobs or pending:
            time.sleep(10)
    if failed:
        raise RuntimeError(str(failed))
    run_sync("report", [])
    run_sync("verify", [])
    publish("verified", [], done, [], [])


if __name__ == "__main__":
    lock = (OUT / "suite.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write(OUT / "runner.pid", str(os.getpid()))
    for path, title in [(LOG, "# Failures"), (SUMMARY / "BUGFIX_LOG.md", "# Repairs")]:
        if not path.exists():
            write(path, title + "\n")
    if not STATE.exists():
        write(STATE, dict(phase="preparing", pid=os.getpid()))
    try:
        prepare()
        schedule()
    except Exception as exc:
        failure(f"Runner stopped {exc}, inspect runner.log")
        traceback.print_exc()
        state = read(STATE)
        state.update(phase="stopped", error=str(exc))
        write(STATE, state)
        raise
