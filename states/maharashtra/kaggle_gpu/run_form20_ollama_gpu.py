"""Resilient Maharashtra Form 20 GPU Runner: keeps Ollama (glm-ocr + qwen3-vl:8b) alive and hot-reloads gpu_worker.py."""
import hashlib
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

NTFY_TOPIC = "mh-delim-gpu-sanjeev-7741"
WORKER_URL = "https://raw.githubusercontent.com/daarshnicsanjeev/delimitation/main/states/maharashtra/kaggle_gpu/gpu_worker.py"
MAX_VM_SECS = int(8.6 * 3600)
START_TS = time.time()


def notify(msg: str, title: str = "Kaggle GPU Runner") -> None:
    print(f"[{title}] {msg}", flush=True)
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=msg.encode("utf-8")[:3800],
            headers={"Title": title},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def _ensure_pkg(pkg: str) -> None:
    try:
        __import__(pkg.split("==")[0].replace("-", "_"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


_ensure_pkg("huggingface_hub")

try:
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("HF_TOKEN")
    if tok:
        os.environ["HF_TOKEN"] = tok
except Exception:
    pass
os.environ["NTFY_TOPIC"] = NTFY_TOPIC


def setup_ollama() -> subprocess.Popen:
    notify("Installing Ollama + zstd...", title="GPU Boot")
    subprocess.run(["bash", "-lc", "which zstd || (apt-get update -qq && apt-get install -y -qq zstd pciutils)"], check=False)
    subprocess.run(["bash", "-lc", "which ollama || curl -fsSL https://ollama.com/install.sh | sh"], check=True)
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    env["OLLAMA_NUM_PARALLEL"] = "2"
    proc = subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdout=open("ollama.log", "w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )
    for _ in range(60):
        try:
            if urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2).status == 200:
                break
        except Exception:
            pass
        time.sleep(2)
    for model in ("glm-ocr", "qwen3-vl:8b"):
        notify(f"Pulling {model}...", title="GPU Boot")
        subprocess.run(["ollama", "pull", model], check=True)
    notify("Ollama READY with glm-ocr + qwen3-vl:8b", title="GPU Ready")
    return proc


srv_proc = None
last_ok_sha = None

while time.time() - START_TS < MAX_VM_SECS:
    if srv_proc is None or srv_proc.poll() is not None:
        try:
            srv_proc = setup_ollama()
        except Exception as e:
            notify(f"Ollama setup failed: {e}; retrying in 60s", title="GPU Retry")
            time.sleep(60)
            continue

    try:
        url = f"{WORKER_URL}?t={int(time.time())}"
        code = urllib.request.urlopen(url, timeout=20).read().decode("utf-8")
        sha = hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]
        if sha != last_ok_sha:
            Path("gpu_worker.py").write_text(code, encoding="utf-8")
            notify(f"Running gpu_worker.py sha={sha}", title="GPU Worker Run")
            res = subprocess.run([sys.executable, "gpu_worker.py"], capture_output=True, text=True)
            if res.returncode == 0:
                last_ok_sha = sha
                notify(f"gpu_worker.py sha={sha} succeeded; watching for new commits", title="GPU Worker Done")
            else:
                err_tail = (res.stdout + "\n" + res.stderr)[-2500:]
                notify(f"gpu_worker.py sha={sha} FAILED (code={res.returncode}):\n{err_tail}", title="GPU Worker Error")
    except Exception as e:
        notify(f"Hot-reload loop error: {e}", title="GPU Loop Error")

    time.sleep(60)

if srv_proc is not None:
    srv_proc.terminate()
notify("Reached 8.6h safe limit; exiting cleanly", title="GPU Clean Exit")
