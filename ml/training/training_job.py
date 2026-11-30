"""Run one background training process and persist its status and logs."""
import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def write_status(path: Path, status: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.job_config).read_text(encoding="utf-8"))
    status_path = Path(config["status_path"])
    log_path = Path(config["log_path"])
    base = {"run_id": config["run_id"], "started_at": datetime.now(timezone.utc).isoformat()}
    write_status(status_path, {**base, "status": "running"})
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            log.write("Command: " + json.dumps(config["command"]) + "\n\n")
            log.flush()
            completed = subprocess.run(config["command"], cwd=config["project_root"], stdout=log,
                                       stderr=subprocess.STDOUT, env=env, text=True, encoding="utf-8",
                                       errors="replace", check=False)
        checkpoint = str(Path(config["run_dir"]) / f"{config['arch']}.pt")
        status = {**base, "status": "completed" if completed.returncode == 0 else "failed",
                  "return_code": completed.returncode, "finished_at": datetime.now(timezone.utc).isoformat(),
                  "checkpoint": checkpoint if completed.returncode == 0 and Path(checkpoint).is_file() else None}
        write_status(status_path, status)
        return completed.returncode
    except Exception as exc:
        with log_path.open("a", encoding="utf-8", errors="replace") as log:
            log.write(f"\nTraining worker error: {exc}\n")
        write_status(status_path, {**base, "status": "failed", "return_code": -1,
                                   "error": str(exc), "finished_at": datetime.now(timezone.utc).isoformat()})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
