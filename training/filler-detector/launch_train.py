import subprocess, sys, os

# Kill any stale training process first
subprocess.run(["pkill", "-f", "train_distilhubert_filler.py"], check=False)

log_path = "/content/train.log"
with open(log_path, "wb") as lf:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "/content/train_distilhubert_filler.py",
            "--epochs",
            "6",
            "--batch-size",
            "48",
            "--num-workers",
            "6",
        ],
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
with open("/content/train.pid", "w") as pf:
    pf.write(str(proc.pid))
print(f"Launched training PID={proc.pid}, logging to {log_path}")
