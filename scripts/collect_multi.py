#!/usr/bin/env python3

import argparse
import atexit
import os
import pty
import select
import signal
import sys
import tempfile
import time
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"
COLLECT_SH = REPO_ROOT / "scripts" / "collect.sh"

START_PROMPT = "Press Enter to start recording"
RECORDING_PROMPT = "Recording... Press Enter again to finish."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multiple collect.sh episodes with scripted Enter timing."
    )
    parser.add_argument("task_name", type=str, help="task name passed to collect.sh")
    parser.add_argument("base_cfg", type=str, help="base config name passed to collect.sh")
    parser.add_argument("num_episode", type=int, help="number of episodes to collect")
    parser.add_argument(
        "episode_seconds",
        type=float,
        nargs="+",
        help="duration in seconds for each episode, in order",
    )
    parser.add_argument(
        "--st_idx",
        type=int,
        default=0,
        help="start episode index passed to collect.sh",
    )
    return parser.parse_args()


def build_temp_config(base_cfg: str, end_episode: int) -> Path:
    source_path = CONFIG_DIR / f"{base_cfg}.yml"
    if not source_path.exists():
        raise FileNotFoundError(f"Config file not found: {source_path}")

    base_config = yaml.safe_load(source_path.read_text(encoding="utf-8")) or {}
    collect_cfg = base_config.get("collect")
    if not isinstance(collect_cfg, dict):
        raise KeyError("Missing collect section in base config")

    collect_cfg = dict(collect_cfg)
    collect_cfg["num_episode"] = end_episode
    base_config["collect"] = collect_cfg

    temp_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".yml",
        prefix=".auto_collect_",
        dir=CONFIG_DIR,
        delete=False,
    )
    with temp_file as handle:
        yaml.safe_dump(base_config, handle, allow_unicode=True, sort_keys=False)

    return Path(temp_file.name)


def pump_output(fd: int, buffer: str) -> tuple[str, bool]:
    try:
        chunk = os.read(fd, 4096)
    except OSError:
        return buffer, False

    if not chunk:
        return buffer, False

    text = chunk.decode(errors="replace")
    sys.stdout.write(text)
    sys.stdout.flush()
    return buffer + text, True


def main() -> int:
    args = parse_args()
    if len(args.episode_seconds) != args.num_episode:
        raise ValueError(
            f"num_episode={args.num_episode} but got {len(args.episode_seconds)} durations"
        )

    end_episode = args.st_idx + args.num_episode
    temp_config_path = build_temp_config(args.base_cfg, end_episode)
    temp_base_cfg = temp_config_path.stem

    collect_cmd = [
        "bash",
        str(COLLECT_SH),
        args.task_name,
        temp_base_cfg,
        "--st_idx",
        str(args.st_idx),
    ]

    child_pid: int | None = None
    master_fd: int | None = None

    def cleanup() -> None:
        nonlocal child_pid, master_fd
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        if master_fd is not None:
            try:
                os.close(master_fd)
            except OSError:
                pass
            master_fd = None
        try:
            temp_config_path.unlink()
        except FileNotFoundError:
            pass

    atexit.register(cleanup)

    def handle_signal(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        child_pid, master_fd = pty.fork()
        if child_pid == 0:
            os.chdir(REPO_ROOT)
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            os.execvpe(collect_cmd[0], collect_cmd, env)

        buffer = ""
        episode_idx = 0
        state = "await_start"
        recording_deadline: float | None = None

        while True:
            read_ready, _, _ = select.select([master_fd], [], [], 0.05)
            if read_ready:
                buffer, alive = pump_output(master_fd, buffer)
                if not alive:
                    break

            progressed = True
            while progressed:
                progressed = False

                if state == "await_start" and START_PROMPT in buffer:
                    buffer = buffer.split(START_PROMPT, 1)[1]
                    os.write(master_fd, b"\n")
                    state = "await_recording"
                    progressed = True
                    continue

                if state == "await_recording" and RECORDING_PROMPT in buffer:
                    buffer = buffer.split(RECORDING_PROMPT, 1)[1]
                    recording_deadline = time.monotonic() + args.episode_seconds[episode_idx]
                    state = "recording"
                    progressed = True
                    continue

                if state == "recording" and recording_deadline is not None:
                    if time.monotonic() >= recording_deadline:
                        os.write(master_fd, b"\n")
                        episode_idx += 1
                        recording_deadline = None
                        state = "await_start"
                        progressed = True
                        continue

        if child_pid is not None:
            try:
                os.waitpid(child_pid, 0)
            except ChildProcessError:
                pass

        return 0

    except KeyboardInterrupt:
        return 130
    finally:
        cleanup()


if __name__ == "__main__":
    raise SystemExit(main())