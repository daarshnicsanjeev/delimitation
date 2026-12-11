"""Hot-reloadable worker executed inside the Kaggle TPU VM against local GLM-5.3-Flash (:8000)."""
import base64
import csv
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

HF_REPO = "daarshnicsanjeev/mh-delimitation-checkpoints"
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "mh-delim-tpu-sanjeev-7741")
OUT_DIR = Path("/kaggle/working/glm53_recovered")


def notify(msg: str, title: str = "TPU Worker") -> None:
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


def ask_glm_strip(png_path: Path, num_cands: int) -> list[int] | None:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    prompt = (
        f"This is a single row from an Indian Election Form 20 table. "
        f"Skip the first two columns (Serial No. and Polling Station). "
        f"Extract ALL {num_cands + 5} integer values from left to right: "
        f"{num_cands} candidate votes, then total_valid_votes, rejected_votes, nota, total_votes, tendered_votes. "
        f"Return ONLY a JSON array of {num_cands + 5} integers."
    )
    body = {
        "model": "glm-5.3-flash",
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read().decode("utf-8"))
    txt = resp["choices"][0]["message"]["content"]
    m = re.search(r"\[[\d,\s]+\]", txt)
    if not m:
        return None
    vals = json.loads(m.group(0))
    if len(vals) != num_cands + 5:
        return None
    if sum(vals[:num_cands]) == vals[-5] and vals[-5] + vals[-4] + vals[-3] == vals[-2]:
        return vals
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hf_token = os.getenv("HF_TOKEN") or None
    api = HfApi(token=hf_token)
    files = api.list_repo_files(HF_REPO, repo_type="dataset")
    passed = {
        f.split("/")[-1].replace("_booths.csv", "")
        for f in files
        if f.startswith("maharashtra/form20/") and f.endswith("_booths.csv")
    }
    partials = sorted(
        {
            f.split("/")[-1].replace("_discrepancies.json", "")
            for f in files
            if f.startswith("maharashtra/form20_partial/") and f.endswith("_discrepancies.json")
        }
        - passed
    )
    notify(f"Worker started: {len(partials)} unpromoted partials on HF", title="TPU Worker Start")

    done_count = 0
    for stem in partials:
        out_json = OUT_DIR / f"{stem}_glm53.json"
        if out_json.exists():
            continue
        strips = [f for f in files if f.startswith(f"maharashtra/form20_partial/{stem}_bad_") and f.endswith(".png")]
        if not strips or len(strips) > 80:
            continue
        csv_p = Path(hf_hub_download(HF_REPO, f"maharashtra/form20_partial/{stem}_partial_booths.csv", repo_type="dataset"))
        with csv_p.open(encoding="utf-8") as fh:
            hdr = next(csv.reader(fh))
        num_cands = len([
            c for c in hdr
            if c not in ("serial_no", "polling_station", "total_valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes")
        ])
        res = {}
        t0 = time.time()
        for sf in strips:
            lp = Path(hf_hub_download(HF_REPO, sf, repo_type="dataset"))
            vals = ask_glm_strip(lp, num_cands)
            if vals:
                res[sf.split("/")[-1]] = vals
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        if hf_token:
            try:
                api.upload_file(
                    path_or_fileobj=str(out_json),
                    path_in_repo=f"maharashtra/glm53_recovered/{stem}_glm53.json",
                    repo_id=HF_REPO,
                    repo_type="dataset",
                )
            except Exception as e:
                print(f"HF upload warning for {stem}: {e}", flush=True)
        done_count += 1
        msg = f"{stem}: {len(res)}/{len(strips)} strips verified in {time.time() - t0:.1f}s"
        print(msg, flush=True)
        notify(msg, title="TPU Strip Progress")

    notify(f"Batch complete: processed {done_count} partials", title="TPU Worker Idle")


if __name__ == "__main__":
    main()
