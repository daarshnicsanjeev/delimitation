"""Hot-reloadable GPU worker v7: full-page 180-DPI glm-ocr with auto-rotation & auto num_cands."""
import base64
import io
import json
import os
import re
import subprocess
import sys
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

QUEUE_URL = "https://raw.githubusercontent.com/daarshnicsanjeev/delimitation/main/states/maharashtra/pending_queue.json"
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "mh-delim-gpu-sanjeev-7741")
DATA_NTFY_TOPIC = os.getenv("DATA_NTFY_TOPIC", "mh-delim-gpu-data-sanjeev-7741")
OUT_DIR = Path("/kaggle/working/gpu_pages_v7")
PDF_DIR = Path("/kaggle/working/pdfs")
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

PRIORITY_STEMS = [
    "2024121974",
    "2024122078",
    "2024122092",
    "2024122352",
    "2024121945",
    "2024122094",
    "2024122373-1",
    "2024121993",
]
DONE_V5 = {
    "2024122315-1",
    "2024122388",
    "2024122356",
    "2024122319-1",
    "2024122013",
    "2024121952",
    "2024122465",
    "2024121983",
}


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
        notify(ch, title=f"GPU_PAGES_V7:{stem}:{i}/{len(chunks)}", topic=DATA_NTFY_TOPIC)
        time.sleep(0.25)
    flag.write_text("ok", encoding="utf-8")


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
            other_rows.append({"label": row_label, "texts": texts[: need + 3]})
    return verified_rows, other_rows


def _infer_num_cands(html: str) -> int | None:
    best_nc, best_hits = None, 0
    for nc in range(4, 36):
        vrows, _ = _parse_tr_rows(html, nc)
        hits = sum(1 for r in vrows if r["vals"][-5] <= 3000)
        if hits > best_hits:
            best_hits = hits
            best_nc = nc
    return best_nc if best_hits >= 2 else None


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


def _render_rot(page: "fitz.Page", rot: int, dpi: int = 180) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    if rot:
        img = img.rotate(rot, expand=True)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    queue = json.loads(urllib.request.urlopen(QUEUE_URL, timeout=20).read().decode("utf-8"))
    url_map = {item["stem"]: item["url"] for item in queue if "stem" in item and "url" in item}
    rest = [
        item["stem"]
        for item in queue
        if item.get("stem", "").startswith("202412")
        and item["stem"] not in DONE_V5
        and item["stem"] not in PRIORITY_STEMS
    ]
    stems = [s for s in PRIORITY_STEMS if s in url_map] + rest

    notify(f"GPU v7 full-page 180-DPI auto-rot started: {len(stems)} 202412* PDFs queued", title="GPU Worker Start")
    done_count = 0
    for stem in stems:
        out_json = OUT_DIR / f"{stem}_pages.json"
        if out_json.exists():
            _export_to_ntfy(stem, out_json)
            continue
        url = url_map.get(stem)
        if not url:
            continue
        pdf_p = PDF_DIR / f"{stem}.pdf"
        if not pdf_p.exists():
            try:
                urllib.request.urlretrieve(url, pdf_p)
            except Exception as e:
                print(f"Download error {stem}: {e}", flush=True)
                continue

        t0 = time.time()
        doc = fitz.open(str(pdf_p))
        best_rot = 0
        num_cands = None
        first_html = ""
        for rot in (0, 90, 270):
            img0 = _render_rot(doc[0], rot)
            try:
                h0 = _ask_glm_ocr_page(img0)
            except Exception:
                h0 = ""
            nc = _infer_num_cands(h0)
            if nc is not None:
                best_rot = rot
                num_cands = nc
                first_html = h0
                break

        if num_cands is None:
            payload = {"stem": stem, "num_pages": len(doc), "num_cands": None, "verified_booths": [], "summary_candidates": []}
            out_json.write_text(json.dumps(payload), encoding="utf-8")
            done_count += 1
            notify(f"{stem} ({len(doc)}p): skipped (0 verified rows on p1 at 0/90/270)", title="GPU v7 Skip")
            continue

        all_verified = []
        summary_candidates = []
        for pno in range(len(doc)):
            html = first_html if pno == 0 else ""
            if not html:
                img = _render_rot(doc[pno], best_rot)
                try:
                    html = _ask_glm_ocr_page(img)
                except Exception as e:
                    html = f"ERR:{e}"
            vrows, orows = _parse_tr_rows(html, num_cands)
            for vr in vrows:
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

        payload = {
            "stem": stem,
            "rot": best_rot,
            "num_pages": len(doc),
            "num_cands": num_cands,
            "verified_booths": all_verified,
            "summary_candidates": summary_candidates,
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _export_to_ntfy(stem, out_json)
        done_count += 1
        msg = f"{stem} ({len(doc)}p, rot={best_rot}, cands={num_cands}): {len(all_verified)} verified booths, {len(summary_candidates)} summaries in {time.time() - t0:.1f}s"
        print(msg, flush=True)
        notify(msg, title="GPU v7 Progress")

    notify(f"Full-page v7 batch complete: {done_count} PDFs", title="GPU Worker Idle")


if __name__ == "__main__":
    main()
