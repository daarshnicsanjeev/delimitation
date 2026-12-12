"""Hot-reloadable TPU worker executed inside the Kaggle TPU VM against local GLM-5.3-Flash (:8000)."""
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
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "mh-delim-tpu-sanjeev-7741")
DATA_NTFY_TOPIC = os.getenv("DATA_NTFY_TOPIC", "mh-delim-tpu-data-sanjeev-7741")
OUT_DIR = Path("/kaggle/working/glm53_pages")
PDF_DIR = Path("/kaggle/working/pdfs")
LLM_URL = "http://127.0.0.1:8000/v1/chat/completions"

PRIORITY_STEMS = [
    "2024122315-1",
    "2024122388",
    "2024122356",
    "2024122319-1",
    "2024122465",
    "2024121983",
]
DONE_STEMS = {
    "2018022715-3", "2018022719", "2018022722", "2018022742-1", "2018022746-1",
    "2018022746-2", "2018022755", "2018022763-2", "2018022774-2", "2018022775",
    "2018022789-1", "20191031100", "2019103111", "2019103120", "2019103120-1",
    "2019103127", "2019103127-1", "2019103130", "2019103159", "2019103165",
    "2019103188", "2019103191", "2019103196", "2024060521", "2024060526",
    "2024060528", "2024060537", "2024060538", "2024060543", "2024060544",
    "2024060561", "2024060571", "2024060572", "2024060576", "2024060582",
    "2024060584", "2024060586", "2024112930", "2024112931", "2024112932",
    "2024112948", "2024112951", "2024112954", "2024112960", "2024112983",
    "2024112985", "2024112991", "2024112996", "2024112998", "2024121910",
    "2024121912", "2024121913", "2024121915", "2024121916", "2024121919",
    "2024121926", "2024121926-1", "2024121929", "2024121932", "2024121934",
    "2024121936", "2024121943", "2024121945", "2024121948", "2024121952",
    "2024121954", "2024121955", "2024121957", "2024121958", "2024121962",
    "2024121971", "2024121977", "2024121978", "2024121980", "2024121986",
    "2024121987", "20241220100", "2024122013", "2024122015", "2024122017",
    "2024122018", "2024122020", "2024122027", "2024122029", "2024122035",
    "2024122037", "2024122039", "2024122040", "2024122045", "2024122046",
    "2024122047", "2024122048", "2024122051", "2024122054-1", "2024122061",
    "2024122062", "2024122067", "2024122070", "2024122073", "2024122077",
    "2024122080", "2024122082", "2024122082-1", "2024122082-2", "2024122084",
    "2024122089", "2024122090", "2024122091", "2024122092", "2024122310",
    "2024122311", "2024122312", "2024122314", "2024122318", "2024122330",
    "2024122331", "2024122336", "2024122339", "2024122341-1", "2024122342",
    "2024122343", "2024122365", "2024122367", "2024122368", "2024122370",
    "2024122372-1", "2024122377", "2024122381", "2024122385", "2024122392",
    "2024122417", "2024122420", "2024122427", "2024122428", "2024122431",
    "2024122447", "2024122448", "2024122462", "2024122469", "2024122477",
    "2025020397",
}
NON_BOOTH_RE = re.compile(
    r"^(table|round|total|postal|progressive|brought|cumulative|no\.?\s*of\s*votes|votes\s*recorded|evm)",
    re.I,
)


def _fetch_hf_done_stems() -> set[str]:
    try:
        url = "https://huggingface.co/api/datasets/daarshnicsanjeev/mh-delimitation-checkpoints/tree/main/maharashtra/form20?limit=1000"
        items = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
        return {
            it["path"].split("/")[-1].replace("_booths.csv", "")
            for it in items
            if it.get("path", "").endswith("_booths.csv")
        }
    except Exception:
        return set()


def notify(msg: str, title: str = "TPU Worker", topic: str | None = None) -> None:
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
        notify(ch, title=f"TPU_PAGES:{stem}:{i}/{len(chunks)}", topic=DATA_NTFY_TOPIC)
        time.sleep(0.25)
    flag.write_text("ok", encoding="utf-8")


def _check_row_math(vals: list[int], num_cands: int) -> bool:
    return (
        len(vals) == num_cands + 5
        and sum(vals[:num_cands]) == vals[-5]
        and vals[-5] + vals[-4] + vals[-3] == vals[-2]
    )


def _parse_rows_any(txt: str, num_cands: int) -> tuple[list[dict], list[dict]]:
    """Parse Gate-1-valid rows from HTML tables, JSON arrays, or markdown lines."""
    need = num_cands + 5
    verified_rows = []
    other_rows = []

    if "<tr" in txt.lower():
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", txt, flags=re.I | re.S):
            cells_raw = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.I | re.S)
            texts = [re.sub(r"<[^>]+>", "", c).strip() for c in cells_raw]
            if not texts:
                continue
            nums = []
            for s in texts:
                sc = s.replace(",", "").strip()
                if not sc or sc in ("-", "—", "–", "nil", "NA", "N/A", "."):
                    nums.append(0)
                else:
                    m_num = re.search(r"\d+", sc)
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
                if _check_row_math(cand, num_cands) and cand[-5] >= 0:
                    matched = cand
                    break
            lbl = " ".join(texts[:2])[:80]
            if matched and not NON_BOOTH_RE.match(lbl.strip()):
                verified_rows.append({"label": lbl, "vals": matched})
            else:
                other_rows.append({"label": lbl, "texts": texts[: need + 3]})
        return verified_rows, other_rows

    for line in txt.splitlines():
        nums = [int(x.replace(",", "")) for x in re.findall(r"\b\d[\d,]*\b", line)]
        if len(nums) >= need:
            for cand in (nums[-need:], nums[2 : 2 + need] if len(nums) >= need + 2 else []):
                if cand and _check_row_math(cand, num_cands) and cand[-5] >= 0 and not NON_BOOTH_RE.match(line.strip()):
                    verified_rows.append({"label": line[:40], "vals": cand})
                    break
    return verified_rows, other_rows


def _infer_num_cands(txt: str) -> int | None:
    best_nc, best_hits = None, 0
    for nc in range(4, 36):
        vrows, _ = _parse_rows_any(txt, nc)
        hits = sum(1 for r in vrows if r["vals"][-5] <= 3000)
        if hits > best_hits:
            best_hits = hits
            best_nc = nc
    return best_nc if best_hits >= 2 else None


def _ask_glm53_page(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    prompt = (
        "Extract the complete Indian Election Form 20 table from this page as an HTML <table> "
        "(preserving every row and every column, using 0 or empty <td></td> for blank/dash cells). "
        "Include all booth rows and any summary rows (Total EVM Votes, Total Postal Ballot Votes, Total Votes Polled)."
    )
    body = {
        "model": "glm-5.3-flash",
        "temperature": 0.0,
        "max_tokens": 4096,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
    }
    req = urllib.request.Request(
        LLM_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=180).read().decode("utf-8"))
    return resp["choices"][0]["message"]["content"]


def _render_rot(page: "fitz.Page", rot: int, dpi: int = 180) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    if rot:
        img = img.rotate(rot, expand=True)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    done_all = DONE_STEMS | _fetch_hf_done_stems()
    queue = json.loads(urllib.request.urlopen(QUEUE_URL, timeout=20).read().decode("utf-8"))
    url_map = {item["stem"]: item["url"] for item in queue if "stem" in item and "url" in item}
    rest = [
        item["stem"]
        for item in queue
        if item.get("stem", "").startswith("202412")
        and item["stem"] not in done_all
        and item["stem"] not in PRIORITY_STEMS
    ]
    stems = [s for s in PRIORITY_STEMS if s in url_map and s not in done_all] + rest

    notify(f"TPU worker v3 started: {len(stems)} 202412* PDFs queued (skip={len(done_all)})", title="TPU Worker Start")
    done_count = 0
    sample_sent = False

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
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                pdf_p.write_bytes(urllib.request.urlopen(req, timeout=30).read())
            except Exception as e:
                print(f"Download error {stem}: {e}", flush=True)
                continue

        t0 = time.time()
        doc = fitz.open(str(pdf_p))
        best_rot = 0
        num_cands = None
        first_txt = ""
        for rot in (0, 90, 270):
            img0 = _render_rot(doc[0], rot)
            try:
                h0 = _ask_glm53_page(img0)
            except Exception as e:
                h0 = f"ERR:{e}"
                if not sample_sent:
                    notify(f"{stem} p1 rot={rot} error: {h0[:300]}", title="TPU Sample Error")
                    sample_sent = True
                break
            if not sample_sent:
                notify(f"{stem} p1 rot={rot}: {h0[:300]}", title="TPU Sample")
                sample_sent = True
            nc = _infer_num_cands(h0)
            if nc is not None:
                best_rot = rot
                num_cands = nc
                first_txt = h0
                break

        if num_cands is None:
            payload = {"stem": stem, "num_pages": len(doc), "num_cands": None, "verified_booths": [], "summary_candidates": []}
            out_json.write_text(json.dumps(payload), encoding="utf-8")
            done_count += 1
            notify(f"{stem} ({len(doc)}p): skipped (0 verified rows on p1)", title="TPU v2 Skip")
            continue

        all_verified = []
        summary_candidates = []
        for pno in range(len(doc)):
            txt = first_txt if pno == 0 else ""
            if not txt:
                img = _render_rot(doc[pno], best_rot)
                try:
                    txt = _ask_glm53_page(img)
                except Exception as e:
                    txt = f"ERR:{e}"
            vrows, orows = _parse_rows_any(txt, num_cands)
            for vr in vrows:
                vr["page"] = pno + 1
                if vr["vals"][-5] <= 3000:
                    all_verified.append(vr)
                else:
                    summary_candidates.append(vr)
            for orow in orows:
                lbl_l = orow["label"].lower()
                if any(k in lbl_l for k in ("total", "evm", "postal", "polled", "polling", "recorded", "ballot", "nota")):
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
        notify(msg, title="TPU Page Progress")

    notify(f"Batch complete: processed {done_count} PDFs", title="TPU Worker Idle")


if __name__ == "__main__":
    main()
