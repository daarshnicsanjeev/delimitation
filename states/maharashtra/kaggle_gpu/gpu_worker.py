"""Hot-reloadable GPU worker v9: 180-DPI glm-ocr + 5-tail/4-tail(NOTA-incl) math + qwen3-vl retry."""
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
from statistics import median

try:
    import fitz
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pymupdf"])
    import fitz

from PIL import Image

QUEUE_URL = "https://raw.githubusercontent.com/daarshnicsanjeev/delimitation/main/states/maharashtra/pending_queue.json"
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "mh-delim-gpu-sanjeev-7741")
DATA_NTFY_TOPIC = os.getenv("DATA_NTFY_TOPIC", "mh-delim-gpu-data-sanjeev-7741")
OUT_DIR = Path("/kaggle/working/gpu_pages_v8")
PDF_DIR = Path("/kaggle/working/pdfs")
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

NON_BOOTH_RE = re.compile(
    r"^(table|round|total|postal|progressive|brought|cumulative|no\.?\s*of\s*votes|votes\s*recorded|evm)",
    re.I,
)

SKIP_STEMS = {
    "2024121910", "20241219100", "2024121912", "2024121913", "2024121915", "2024121916", "2024121919",
    "2024121920", "2024121922", "2024121925", "2024121926", "2024121926-1", "2024121929", "2024121932", "2024121934",
    "2024121936", "2024121937", "2024121943", "2024121945", "2024121948", "2024121952", "2024121953", "2024121954",
    "2024121955", "2024121957", "2024121958", "2024121962", "2024121965", "2024121966", "2024121971", "2024121971-1",
    "2024121974", "2024121977", "2024121978", "2024121980", "2024121983", "2024121984", "2024121986",
    "2024121987", "2024121990", "2024121992", "2024121993", "2024121996", "2024121998",
    "20241220100", "2024122013", "2024122015", "2024122016", "2024122017", "2024122018", "2024122019",
    "2024122020", "2024122023", "2024122025", "2024122027", "2024122028", "2024122029", "2024122030", "2024122034",
    "2024122035", "2024122036", "2024122037", "2024122039", "2024122040", "2024122041", "2024122042",
    "2024122045", "2024122046", "2024122047", "2024122048", "2024122049", "2024122051", "2024122052",
    "2024122054", "2024122054-1", "2024122055", "2024122057", "2024122059", "2024122060", "2024122061", "2024122062", "2024122065", "2024122066", "2024122067",
    "2024122070", "2024122071", "2024122073", "2024122075", "2024122077", "2024122078", "2024122079", "2024122080", "2024122082",
    "2024122082-1", "2024122082-2", "2024122083", "2024122084", "2024122088", "2024122089", "2024122090", "2024122091",
    "2024122092", "2024122094", "2024122097", "2024122310", "2024122311", "2024122312", "2024122314", "2024122315", "2024122315-1",
    "2024122318", "2024122330", "2024122331", "2024122336", "2024122339", "2024122341-1",
    "2024122342", "2024122343", "2024122352", "2024122365", "2024122367", "2024122368",
    "2024122370", "2024122372-1", "2024122373-1", "2024122377", "2024122381", "2024122385",
    "2024122392", "2024122417", "2024122420", "2024122427", "2024122428", "2024122431",
    "2024122447", "2024122448", "2024122462", "2024122469", "2024122477",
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
        notify(ch, title=f"GPU_PAGES_V8:{stem}:{i}/{len(chunks)}", topic=DATA_NTFY_TOPIC)
        time.sleep(0.25)
    flag.write_text("ok", encoding="utf-8")


def _match_row_layout(int_vals: list[int], num_cands: int) -> tuple[list[int], str, int] | None:
    for need, layout in ((num_cands + 5, "5_tail"), (num_cands + 4, "nota_incl_4"), (num_cands + 4, "4_tail_no_tot")):
        cands = []
        if len(int_vals) >= need:
            cands.append(int_vals[-need:])
            if len(int_vals) >= need + 2:
                cands.append(int_vals[2 : 2 + need])
                cands.append(int_vals[1 : 1 + need])
        if len(int_vals) == need - 1:
            cands.append(int_vals + [0])
        for cand in cands:
            if layout == "5_tail":
                if sum(cand[:num_cands]) == cand[-5] and cand[-5] + cand[-4] + cand[-3] == cand[-2] and cand[-5] > 0:
                    return cand, layout, cand[-5]
            elif layout == "nota_incl_4":
                if sum(cand[: num_cands + 1]) == cand[-3] and cand[-3] > 0:
                    return cand, layout, cand[-3]
            elif layout == "4_tail_no_tot":
                if sum(cand[:num_cands]) == cand[-4] and cand[-4] > 0:
                    return cand, layout, cand[-4]
    return None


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
        hit = _match_row_layout(int_vals, num_cands)
        row_label = " ".join(texts[:2])[:80]
        if hit:
            matched, layout, tv = hit
            verified_rows.append({"label": row_label, "vals": matched, "layout": layout, "tv": tv})
        else:
            other_rows.append({"label": row_label, "texts": texts[: need + 3]})
    return verified_rows, other_rows


def _infer_num_cands(html: str) -> int | None:
    best_nc, best_hits = None, 0
    for nc in range(4, 36):
        vrows, _ = _parse_tr_rows(html, nc)
        hits = sum(1 for r in vrows if r["tv"] <= 3000 and not NON_BOOTH_RE.match(r["label"]))
        if hits > best_hits:
            best_hits = hits
            best_nc = nc
    return best_nc if best_hits >= 2 else None


def _ask_ollama_page(img: Image.Image, model: str = "glm-ocr") -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    if model == "glm-ocr":
        body = {
            "model": "glm-ocr",
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 4096},
            "messages": [{"role": "user", "content": "Table Recognition:", "images": [b64]}],
        }
    else:
        body = {
            "model": "qwen3-vl:8b",
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 4096},
            "messages": [{
                "role": "user",
                "content": "Extract the complete Form 20 table from this page as an HTML <table> with <tr> and <td> tags, using 0 for blank/dash cells.",
                "images": [b64],
            }],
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


def _hf_promoted_stems() -> set[str]:
    try:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files("daarshnicsanjeev/mh-delimitation-checkpoints", repo_type="dataset")
        return {f.rsplit("/", 1)[-1].replace("_booths.csv", "") for f in files if f.startswith("maharashtra/form20/") and f.endswith("_booths.csv")}
    except Exception:
        return set()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    skip = SKIP_STEMS | _hf_promoted_stems()
    queue = json.loads(urllib.request.urlopen(QUEUE_URL, timeout=20).read().decode("utf-8"))
    url_map = {item["stem"]: item["url"] for item in queue if "stem" in item and "url" in item}
    stems_202412 = [item["stem"] for item in queue if item.get("stem", "").startswith("202412") and item["stem"] not in skip]
    stems_other = [item["stem"] for item in queue if not item.get("stem", "").startswith("202412") and item["stem"] not in skip]
    stems = stems_202412 + stems_other

    notify(f"GPU v8 started: {len(stems)} remaining PDFs queued ({len(stems_202412)} 202412* + {len(stems_other)} other)", title="GPU Worker Start")
    done_count = 0
    for stem in stems:
        out_json = OUT_DIR / f"{stem}_pages.json"
        if out_json.exists():
            try:
                old = json.loads(out_json.read_text(encoding="utf-8"))
                if old.get("num_cands") is not None or old.get("worker_ver", 0) >= 9:
                    _export_to_ntfy(stem, out_json)
                    continue
            except Exception:
                pass
        url = url_map.get(stem)
        if not url:
            continue
        pdf_p = PDF_DIR / f"{stem}.pdf"
        if not pdf_p.exists():
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    pdf_p.write_bytes(r.read())
            except Exception as e:
                print(f"Download error {stem}: {e}", flush=True)
                continue

        t0 = time.time()
        doc = fitz.open(str(pdf_p))
        best_rot, num_cands, first_html = 0, None, ""
        for rot in (0, 90, 270):
            img0 = _render_rot(doc[0], rot)
            try:
                h0 = _ask_ollama_page(img0, "glm-ocr")
            except Exception:
                h0 = ""
            nc = _infer_num_cands(h0)
            if nc is not None:
                best_rot, num_cands, first_html = rot, nc, h0
                break

        if num_cands is None:
            payload = {"stem": stem, "worker_ver": 9, "num_pages": len(doc), "num_cands": None, "verified_booths": [], "summary_candidates": []}
            out_json.write_text(json.dumps(payload), encoding="utf-8")
            done_count += 1
            notify(f"{stem} ({len(doc)}p): skipped (0 verified rows on p1 at 0/90/270)", title="GPU v9 Skip")
            continue

        all_verified: list[dict] = []
        seen_vecs: set[tuple[int, ...]] = set()
        summary_candidates: list[dict] = []
        by_page: dict[int, int] = {}

        for pno in range(len(doc)):
            html = first_html if pno == 0 else ""
            if not html:
                img = _render_rot(doc[pno], best_rot)
                try:
                    html = _ask_ollama_page(img, "glm-ocr")
                except Exception as e:
                    html = f"ERR:{e}"
            vrows, orows = _parse_tr_rows(html, num_cands)
            for vr in vrows:
                vr["page"] = pno + 1
                if vr["tv"] > 3000 or NON_BOOTH_RE.match(vr["label"]):
                    summary_candidates.append(vr)
                else:
                    tv = tuple(vr["vals"])
                    if tv not in seen_vecs:
                        seen_vecs.add(tv)
                        all_verified.append(vr)
                        by_page[pno + 1] = by_page.get(pno + 1, 0) + 1
            for orow in orows:
                lbl_l = orow["label"].lower()
                if any(k in lbl_l for k in ("total", "evm", "postal", "polled")):
                    orow["page"] = pno + 1
                    summary_candidates.append(orow)

        # Auto-retry short pages (<= 4 pages) with qwen3-vl:8b if summary totals don't match yet
        sum_evms = [s["tv"] for s in summary_candidates if isinstance(s.get("tv"), int) and s["tv"] > 10000]
        cur_sum = sum(b["tv"] for b in all_verified)
        if sum_evms and cur_sum != max(sum_evms) and by_page:
            med = median(by_page.values())
            short_pages = [p for p in range(1, len(doc) + 1) if by_page.get(p, 0) < med]
            for p in short_pages[:4]:
                img = _render_rot(doc[p - 1], best_rot, dpi=200)
                try:
                    html = _ask_ollama_page(img, "qwen3-vl:8b")
                except Exception:
                    continue
                vrows, _ = _parse_tr_rows(html, num_cands)
                for vr in vrows:
                    vr["page"] = p
                    if vr["tv"] <= 3000 and not NON_BOOTH_RE.match(vr["label"]):
                        tv = tuple(vr["vals"])
                        if tv not in seen_vecs:
                            seen_vecs.add(tv)
                            all_verified.append(vr)

        payload = {
            "stem": stem,
            "worker_ver": 9,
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
        notify(msg, title="GPU v8 Progress")

    notify(f"Full-page v8 batch complete: {done_count} PDFs", title="GPU Worker Idle")


if __name__ == "__main__":
    main()
