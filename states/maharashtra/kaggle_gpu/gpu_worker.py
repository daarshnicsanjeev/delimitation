"""Hot-reloadable GPU worker executing Form 20 strip recovery via local Ollama (glm-ocr + qwen3-vl:8b)."""
import base64
import csv
import io
import json
import os
import re
import tarfile
import time
import urllib.request
import zlib
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps

HF_REPO = "daarshnicsanjeev/mh-delimitation-checkpoints"
RELEASE_URL = "https://github.com/daarshnicsanjeev/delimitation/releases/download/form20-partials-le80/partials_le80.tar.gz"
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "mh-delim-gpu-sanjeev-7741")
DATA_NTFY_TOPIC = os.getenv("DATA_NTFY_TOPIC", "mh-delim-gpu-data-sanjeev-7741")
OUT_DIR = Path("/kaggle/working/gpu_recovered_v4")
V3_DIR = Path("/kaggle/working/gpu_recovered_v3")
CACHE_DIR = Path("/kaggle/working/partials_le80")
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def notify(msg: str, title: str = "GPU Worker", topic: str | None = None) -> None:
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{topic or NTFY_TOPIC}",
            data=msg.encode("utf-8")[:3800],
            headers={"Title": title},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def _export_to_ntfy(stem: str, out_json: Path) -> None:
    flag = out_json.with_suffix(".json.exported")
    if flag.exists() or not out_json.exists():
        return
    raw = out_json.read_bytes()
    b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    chunk_sz = 2800
    chunks = [b64[i : i + chunk_sz] for i in range(0, len(b64), chunk_sz)] or [""]
    for i, ch in enumerate(chunks, 1):
        notify(ch, title=f"GPU_JSON_V4:{stem}:{i}/{len(chunks)}", topic=DATA_NTFY_TOPIC)
        time.sleep(0.25)
    flag.write_text("ok", encoding="utf-8")


def _check_row_math(vals: list[int], num_cands: int) -> bool:
    return (
        len(vals) == num_cands + 5
        and sum(vals[:num_cands]) == vals[-5]
        and vals[-5] + vals[-4] + vals[-3] == vals[-2]
    )


def _extract_tail_ints(txt: str, need: int) -> list[int] | None:
    num_cands = need - 5
    if "<td" in txt.lower():
        cells_raw = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", txt, flags=re.I | re.S)
        parsed = []
        for c in cells_raw:
            s = re.sub(r"<[^>]+>", "", c).strip()
            s = s.replace(",", "")
            if not s or s in ("-", "—", "–", "nil", "NA", "N/A", "."):
                parsed.append(0)
            else:
                m_num = re.search(r"\d+", s)
                parsed.append(int(m_num.group(0)) if m_num else None)
        # Keep only rows/windows of integer values
        clean = [x if x is not None else 0 for x in parsed]
        cands = []
        if len(clean) >= need:
            cands.append(clean[-need:])
            if len(clean) >= need + 2:
                cands.append(clean[2 : 2 + need])
                cands.append(clean[1 : 1 + need])
        if len(clean) == need - 1:
            cands.append(clean + [0])
        if len(clean) >= need + 1:
            cands.append(clean[-(need - 1) :] + [0])
        for cand in cands:
            if _check_row_math(cand, num_cands):
                return cand
        if cands:
            return cands[0]

    m = re.search(r"\[[\d,\s]+\]", txt)
    if m:
        try:
            vals = [int(x) for x in json.loads(m.group(0))]
            if len(vals) == need:
                return vals
            if len(vals) > need:
                return vals[-need:]
        except Exception:
            pass
    nums = [int(x) for x in re.findall(r"\b\d+\b", txt)]
    if len(nums) >= need:
        return nums[-need:]
    return None


def _encode_upscaled(png_path: Path, scale: float = 2.5) -> str:
    try:
        with Image.open(png_path) as im:
            rgb = im.convert("RGB")
            up = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)), Image.Resampling.LANCZOS)
            padded = ImageOps.expand(up, border=16, fill="white")
            buf = io.BytesIO()
            padded.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return base64.b64encode(png_path.read_bytes()).decode("ascii")


def ask_ollama_strip(png_path: Path, num_cands: int, model: str) -> tuple[list[int] | None, str]:
    b64 = _encode_upscaled(png_path)
    need = num_cands + 5
    if model == "glm-ocr":
        prompt = "Table Recognition:"
        body = {
            "model": model,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 512},
            "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        }
    else:
        prompt = (
            f"This is one horizontal row from an Indian Election Form 20 table. "
            f"Ignore the first two columns (Serial No. and Polling Station Name). "
            f"Read the remaining {need} integer vote columns from left to right: "
            f"{num_cands} candidate votes, total_valid_votes, rejected_votes, nota, total_votes, tendered_votes. "
            f"Return ONLY a JSON array of {need} integers."
        )
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 512},
            "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read().decode("utf-8"))
    txt = resp.get("message", {}).get("content", "")
    return _extract_tail_ints(txt, need), txt


def _ensure_release_cache() -> Path:
    if not (CACHE_DIR / "_done.flag").exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tar_p = CACHE_DIR / "partials_le80.tar.gz"
        urllib.request.urlretrieve(RELEASE_URL, tar_p)
        with tarfile.open(tar_p, "r:gz") as tf:
            tf.extractall(CACHE_DIR)
        tar_p.unlink(missing_ok=True)
        (CACHE_DIR / "_done.flag").write_text("ok", encoding="utf-8")
    return CACHE_DIR


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hf_token = os.getenv("HF_TOKEN") or None
    api = HfApi(token=hf_token) if hf_token else None

    if api is not None:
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
        source = "hf"
    else:
        cdir = _ensure_release_cache()
        partials = sorted(p.name.replace("_discrepancies.json", "") for p in cdir.glob("*_discrepancies.json"))
        files = []
        source = "github_release"

    notify(f"GPU worker started ({source}): {len(partials)} partials queued", title="GPU Worker Start")

    done_count = 0
    for stem in partials:
        out_json = OUT_DIR / f"{stem}_ollama.json"
        if out_json.exists():
            _export_to_ntfy(stem, out_json)
            continue
        if source == "hf":
            strips = [f for f in files if f.startswith(f"maharashtra/form20_partial/{stem}_bad_") and f.endswith(".png")]
            if not strips or len(strips) > 80:
                continue
            csv_p = Path(hf_hub_download(HF_REPO, f"maharashtra/form20_partial/{stem}_partial_booths.csv", repo_type="dataset"))
            strip_paths = [Path(hf_hub_download(HF_REPO, sf, repo_type="dataset")) for sf in strips]
        else:
            strip_paths = sorted(CACHE_DIR.glob(f"{stem}_bad_*.png"))
            csv_p = CACHE_DIR / f"{stem}_partial_booths.csv"
            if not strip_paths or not csv_p.exists():
                continue

        with csv_p.open(encoding="utf-8") as fh:
            hdr = next(csv.reader(fh))
        num_cands = len([
            c for c in hdr
            if c not in ("serial_no", "polling_station", "total_valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes")
        ])
        verified = {}
        v3_p = V3_DIR / f"{stem}_ollama.json"
        if v3_p.exists():
            try:
                verified.update(json.loads(v3_p.read_text(encoding="utf-8")).get("verified", {}))
            except Exception:
                pass
        guesses = {}
        t0 = time.time()
        todo = [lp for lp in strip_paths if lp.name not in verified]
        still_pending = []
        for idx, lp in enumerate(todo, 1):
            try:
                vals, raw = ask_ollama_strip(lp, num_cands, "glm-ocr")
            except Exception as e:
                vals, raw = None, f"ERR:{e}"
            if vals and _check_row_math(vals, num_cands):
                verified[lp.name] = vals
            else:
                guesses[lp.name] = {"model": "glm-ocr-2.5x", "vals": vals, "raw": raw[:350]}
                still_pending.append(lp)
            if idx % 15 == 0:
                notify(f"{stem} v4 glm-ocr {idx}/{len(todo)} (verified={len(verified)}/{len(strip_paths)})", title="GPU Strip Heartbeat")

        for idx, lp in enumerate(still_pending, 1):
            try:
                vals, raw = ask_ollama_strip(lp, num_cands, "qwen3-vl:8b")
            except Exception as e:
                vals, raw = None, f"ERR:{e}"
            if vals and _check_row_math(vals, num_cands):
                verified[lp.name] = vals
                guesses.pop(lp.name, None)
            elif vals or raw:
                guesses[lp.name] = {"model": "qwen3-vl-2.5x", "vals": vals, "raw": raw[:350]}
            if idx % 15 == 0:
                notify(f"{stem} v4 qwen3-vl {idx}/{len(still_pending)} (verified={len(verified)}/{len(strip_paths)})", title="GPU Strip Heartbeat")

        out_payload = {"verified": verified, "guesses": guesses, "total_strips": len(strip_paths)}
        out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        _export_to_ntfy(stem, out_json)
        if api is not None:
            try:
                api.upload_file(
                    path_or_fileobj=str(out_json),
                    path_in_repo=f"maharashtra/ollama_recovered/{stem}_ollama.json",
                    repo_id=HF_REPO,
                    repo_type="dataset",
                )
            except Exception as e:
                print(f"HF upload warning for {stem}: {e}", flush=True)
        done_count += 1
        msg = f"{stem}: {len(verified)}/{len(strip_paths)} verified, {len(guesses)} guesses in {time.time() - t0:.1f}s"
        print(msg, flush=True)
        notify(msg, title="GPU Strip Progress")

    notify(f"Batch complete: processed {done_count} partials", title="GPU Worker Idle")


if __name__ == "__main__":
    main()
