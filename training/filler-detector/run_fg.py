import subprocess, sys, time, threading

LOG_PATH = "/content/train.log"
cmd = [
    sys.executable, "-u", "/content/train_distilhubert_filler.py",
    "--epochs", "6",
    "--batch-size", "0",
    "--grad-accum", "0",
    "--num-workers", "6",
]

last_status = ["starting..."]
stop_hb = threading.Event()

def heartbeat():
    t0 = time.time()
    while not stop_hb.wait(30.0):
        mins = int((time.time() - t0) // 60)
        secs = int((time.time() - t0) % 60)
        print(f"[hb {mins:02d}:{secs:02d}] {last_status[0]}", flush=True)

hb_thread = threading.Thread(target=heartbeat, daemon=True)
hb_thread.start()

print("[run_fg] launching training (full logs -> /content/train.log)...", flush=True)
rc = 1
try:
    with open(LOG_PATH, "w", buffering=1) as log_f:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        for line in proc.stdout:
            log_f.write(line)
            s = line.strip()
            if s and (
                s.startswith("[")
                or s.startswith("->")
                or "Traceback" in s
                or "Error" in s
            ):
                last_status[0] = s[:140]
                # Echo major milestones directly so we see them immediately
                if any(k in s for k in ("[env]", "[data]", "[epoch ", "[AMI test@", "[ICSI eval@", "[verify:", "[done]", "Error", "Traceback")):
                    print(s, flush=True)
        rc = proc.wait()
finally:
    stop_hb.set()

print(f"[run_fg] exited with code {rc}", flush=True)
if rc != 0:
    sys.exit(rc)
