"""Hot-reloadable GPU worker v5: full-page Form 20 Table Recognition via Ollama glm-ocr."""
import base64
import csv
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import zlib
from pathlib import Path

try:
    import fitz
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pymupdf"])
    import fitz

from PIL import Image

RELEASE_URL = "https://github.com/daarshnicsanjeev/delimitation/releases/download/form20-partials-le80/partials_le80.tar.gz"
QUEUE_URL = "https://raw.githubusercontent.com/daarshnicsanjeev/delimitation/main/states/maharashtra/pending_queue.json"
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "mh-delim-gpu-sanjeev-7741")
DATA_NTFY_TOPIC = os.getenv("DATA_NTFY_TOPIC", "mh-delim-gpu-data-sanjeev-7741")
OUT_DIR = Path("/kaggle/working/gpu_bands_v6")
CACHE_DIR = Path("/kaggle/working/partials_le80")
PDF_DIR = Path("/kaggle/working/pdfs")
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

TARGET_STEMS = [
    "2024122315-1",
    "2024122388",
    "2024122356",
    "2024122319-1",
    "2024122013",
    "2024121952",
    "2024122465",
    "2024121983",
]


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
        notify(ch, title=f"GPU_PAGES_V5:{stem}:{i}/{len(chunks)}", topic=DATA_NTFY_TOPIC)
        time.sleep(0.25)
    flag.write_text("ok", encoding="utf-8")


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


def _check_row_math(vals: list[int], num_cands: int) -> bool:
    return (
        len(vals) == num_cands + 5
        and sum(vals[:num_cands]) == vals[-5]
        and vals[-5] + vals[-4] + vals[-3] == vals[-2]
    )


def _parse_tr_rows(html: str, num_cands: int) -> tuple[list[dict], list[dict]]:
    need = num_cands + 5
    verified_rows = []
    other_rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.I | re.S):
        cells_raw = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.I | re.S)
        texts = [re.sub(r"<[^>]+>", "", c).strip() for c in cells_raw]
        if not texts:
            continue
        nums = []
        for s in texts:
            s_clean = s.replace(",", "").strip()
            if not s_clean or s_clean in ("-", "—", "–", "nil", "NA", "N/A", "."):
                nums.append(0)
            else:
                m_num = re.search(r"\d+", s_clean)
                nums.append(int(m_num.group(0)) if m_num else None)

        int_vals = [x if x is not None else 0 for x in nums]
        matched = None
        cands = []
        if len(int_vals) >= need:
            cands.append(int_vals[-need:])
            if len(int_vals) >= need + 2:
                cands.append(int_vals[2 : 2 + need])
                cands.append(int_vals[1 : 1 + need])
        if len(int_vals) == need - 1:
            cands.append(int_vals + [0])
        for cand in cands:
            if _check_row_math(cand, num_cands) and cand[-5] > 0:
                matched = cand
                break
        row_label = " ".join(texts[:2])[:80]
        if matched:
            verified_rows.append({"label": row_label, "vals": matched})
        else:
            other_rows.append({"label": row_label, "texts": texts[:need + 3]})
    return verified_rows, other_rows


def _ask_glm_ocr_page(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    body = {
        "model": "glm-ocr",
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 4096},
        "messages": [{"role": "user", "content": "Table Recognition:", "images": [b64]}],
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=180).read().decode("utf-8"))
    return resp.get("message", {}).get("content", "")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    cdir = _ensure_release_cache()

    queue = json.loads(urllib.request.urlopen(QUEUE_URL, timeout=20).read().decode("utf-8"))
    url_map = {item["stem"]: item["url"] for item in queue if "stem" in item and "url" in item}

    notify(f"GPU v5 full-page glm-ocr started for {len(TARGET_STEMS)} stems", title="GPU Worker Start")
    done_count = 0
    for stem in TARGET_STEMS:
        out_json = OUT_DIR / f"{stem}_pages.json"
        if out_json.exists():
            _export_to_ntfy(stem, out_json)
            continue
        url = url_map.get(stem)
        csv_p = cdir / f"{stem}_partial_booths.csv"
        if not url or not csv_p.exists():
            continue
        with csv_p.open(encoding="utf-8") as fh:
            hdr = next(csv.reader(fh))
        num_cands = len([
            c for c in hdr
            if c not in ("serial_no", "polling_station", "total_valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes")
        ])

        pdf_p = PDF_DIR / f"{stem}.pdf"
        if not pdf_p.exists():
            urllib.request.urlretrieve(url, pdf_p)

        t0 = time.time()
        doc = fitz.open(str(pdf_p))
        all_verified = []
        seen_keys = set()
        summary_candidates = []
        for pno in range(len(doc)):
            pix = doc[pno].get_pixmap(dpi=250)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            h = img.height
            # Slice into 4 overlapping horizontal bands (~6-8 rows each) so glm-ocr never truncates
            step = max(1, h // 4)
            ov = max(40, h // 16)
            bands = []
            for bi in range(4):
                y0 = max(0, bi * step - (ov if bi > 0 else 0))
                y1 = min(h, (bi + 1) * step + (ov if bi < 3 else 0))
                bands.append(img.crop((0, y0, img.width, y1)))

            for bi, band in enumerate(bands):
                try:
                    html = _ask_glm_ocr_page(band)
                except Exception as e:
                    html = f"ERR:{e}"
                vrows, orows = _parse_tr_rows(html, num_cands)
                for vr in vrows:
                    key = tuple(vr["vals"])
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    vr["page"] = pno + 1
                    if vr["vals"][-5] <= 3000:
                        all_verified.append(vr)
                    else:
                        summary_candidates.append(vr)
                for orow in orows:
                    lbl_l = orow["label"].lower()
                    if any(k in lbl_l for k in ("total", "evm", "postal", "polled")):
                        orow["page"] = pno + 1
                        summary_candidates.append(orow)
                if done_count == 0 and pno == 0 and bi == 1:
                    notify(f"{stem} p1b2: {len(vrows)} verified, {len(orows)} other | {html[:240]}", title="GPU Band Sample")

        payload = {
            "stem": stem,
            "num_pages": len(doc),
            "num_cands": num_cands,
            "verified_booths": all_verified,
            "summary_candidates": summary_candidates,
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _export_to_ntfy(stem, out_json)
        done_count += 1
        msg = f"{stem} ({len(doc)}p): {len(all_verified)} verified booths, {len(summary_candidates)} summaries in {time.time() - t0:.1f}s"
        print(msg, flush=True)
        notify(msg, title="GPU Page Progress")

    notify(f"Full-page v5 batch complete: {done_count} PDFs", title="GPU Worker Idle")


if __name__ == "__main__":
    main()
