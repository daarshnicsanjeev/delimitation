"""Key-free Kaggle T4 VLM recovery runner for Maharashtra Form 20 PDFs."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import requests
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

for _pkg in ("pdfplumber", "pypdfium2", "pillow"):
    try:
        __import__("PIL" if _pkg == "pillow" else _pkg)
    except ImportError:  # pragma: no cover
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import pdfplumber  # noqa: E402


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"
VLM_SENTINEL_PATH = "maharashtra/FORM20_VLM_COMPLETE.json"
HEARTBEAT_REPO_PATH = "maharashtra/maharashtra_heartbeat.txt"
FORM20_REPO_PREFIX = "maharashtra/form20"

PRIMARY_VLM_ID = "Qwen/Qwen4-35B-A3B"
FALLBACK_VLM_ID = "Qwen/Qwen3-VL-8B-Instruct"
OLLAMA_MODEL = "glm-ocr"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OPENROUTER_FREE_VISION_MODELS = [
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
]

MAX_RETRIES = 5
BATCH_CHUNK_SIZE = 25
CHECKPOINT_EVERY = 5
MAX_RUNTIME_SECONDS = 10.5 * 3600
MAX_VLM_PAGE_SECONDS = 90.0
ZERO_TOKENS = {"", "-", "--", "nil", "nill", "na", "n.a."}

VLM_FORM20_PROMPT = (
    "You are reading a scanned Indian Election Form 20 (Final Result Sheet), possibly with mixed "
    "Marathi/Devanagari and English text. If this page is NOT a Form 20 result table (e.g. a notice, "
    'cover page, or map), return ONLY {"non_form20": true}. Otherwise extract ONLY valid JSON with no markdown fences:\n'
    '{"constituency_name": "<AC No-Name or UNKNOWN>", "total_electors": <int or null>, '
    '"candidates": ["<cand1>", ...], '
    '"booths": [{"serial_no": "<str>", "polling_station": "<str>", "votes": [<int>, ...], '
    '"total_valid_votes": <int>, "rejected_votes": <int>, "nota": <int>, "total_votes": <int>, '
    '"tendered_votes": <int>}], '
    '"summaries": [{"label": "Total EVM Votes"|"Total Postal Ballot Votes"|"Total Votes Polled", '
    '"votes": [<int>, ...], "total_valid_votes": <int>, "rejected_votes": <int>, '
    '"nota": <int>, "total_votes": <int>, "tendered_votes": <int>}]}'
)


class Form20ParseError(Exception):
    """Base Form 20 parsing error."""


class NonForm20PDFError(Form20ParseError):
    """PDF has text but is not a booth-wise Form 20 result sheet."""


class ScannedPDFError(Form20ParseError):
    """PDF is image-only and requires VLM/OCR."""


@dataclass
class BoothVoteRow:
    serial_no: str
    polling_station: str
    candidate_votes: dict[str, int]
    total_valid_votes: int
    rejected_votes: int
    nota: int
    total_votes: int
    tendered_votes: int


@dataclass
class SummaryVoteRow:
    label: str
    candidate_votes: dict[str, int]
    total_valid_votes: int
    rejected_votes: int
    nota: int
    total_votes: int
    tendered_votes: int


@dataclass
class Form20Constituency:
    source_pdf: str
    constituency_name: str
    total_electors: int | None
    candidates: list[str]
    booths: list[BoothVoteRow]
    summaries: dict[str, SummaryVoteRow]


def _clean_cell(value: str | None) -> str:
    return " ".join(value.split()).strip() if value else ""


def _parse_int(value: object, *, field_name: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    cleaned = _clean_cell(str(value) if value is not None else "").replace(",", "")
    if cleaned.lower() in ZERO_TOKENS:
        return 0
    if not re.fullmatch(r"-?\d+", cleaned):
        raise Form20ParseError(f"Malformed integer for {field_name}: {value!r}")
    return int(cleaned)


def _extract_metadata(first_page_text: str) -> tuple[str, int | None]:
    constituency = "UNKNOWN"
    for pat in (
        r"Name of (?:the )?Assembly\s*/\s*segment\s*[.\s:]*([^\r\n]+?)(?:\s+Assembly Election|\s*$)",
        r"Assembly Constituency(?:\s+from\s+the)?\s*[:\-]+\s*([^\r\n]+)",
        r"from\s+the\s*[:\-]+\s*(\d+\s*[- ]?\s*[A-Za-z][^\r\n]*?)(?:\s+Assembly|\s*$)",
    ):
        m_ac = re.search(pat, first_page_text, re.IGNORECASE | re.MULTILINE)
        if m_ac:
            constituency = m_ac.group(1).strip(" .:-")
            break
    total_electors: int | None = None
    m_el = re.search(r"Total No\. of Electors[^\d\r\n]*(\d[\d,]*)", first_page_text, re.IGNORECASE)
    if m_el:
        total_electors = int(m_el.group(1).replace(",", ""))
    return constituency, total_electors


def _is_main_header_row(row: list[str | None]) -> bool:
    head = " ".join(_clean_cell(c).lower() for c in row[:2])
    return ("polling" in head and ("serial" in head or "sr." in head or "no." in head)) or (
        "assembly segment" in head or "assembly segments" in head
    )


def _is_candidate_header_row(row: list[str | None], data_start_col: int) -> bool:
    if len(row) < data_start_col + 6 or _clean_cell(row[0]) != "":
        return False
    cand_slice = row[data_start_col:-5]
    if not any(_clean_cell(c) for c in cand_slice):
        return False
    if all(re.fullmatch(r"\d+", _clean_cell(c)) or _clean_cell(c) == "" for c in cand_slice):
        return False
    return True


def _is_placeholder_row(row: list[str | None], data_start_col: int) -> bool:
    joined = " ".join(_clean_cell(c) for c in row[data_start_col:] if _clean_cell(c)).lower()
    return "to be filled in the case of election" in joined


def _normalize_summary_label(label_raw: str) -> str:
    low = label_raw.lower()
    if "evm" in low:
        return "Total EVM Votes"
    if "postal" in low:
        return "Total Postal Ballot Votes"
    if "total" in low and ("polled" in low or "votes" in low):
        return "Total Votes Polled"
    return label_raw


def parse_digital_form20_pdf(pdf_path: Path) -> Form20Constituency:
    """Parse digital text-table Form 20 PDFs cleanly via pdfplumber."""
    candidates: list[str] = []
    booths: list[BoothVoteRow] = []
    summaries: dict[str, SummaryVoteRow] = {}
    constituency_name = "UNKNOWN"
    total_electors: int | None = None
    saw_segment_summary_only = False

    with pdfplumber.open(pdf_path) as pdf:
        if not pdf.pages:
            raise Form20ParseError(f"{pdf_path.name} has 0 pages")
        first_text = pdf.pages[0].extract_text() or ""
        if not first_text.strip():
            raise ScannedPDFError(f"{pdf_path.name} is a scanned image PDF")

        upper_text = first_text.upper()
        if "FORM 20" not in upper_text and "FINAL RESULT SHEET" not in upper_text:
            first_line = " | ".join(line.strip() for line in first_text.splitlines()[:3] if line.strip())
            raise NonForm20PDFError(f"{pdf_path.name} is not a Form 20 result sheet (header: {first_line!r})")

        constituency_name, total_electors = _extract_metadata(first_text)
        for page in pdf.pages:
            clean_page = page.filter(
                lambda obj: not (
                    obj.get("object_type") == "char"
                    and obj.get("top", 0) > page.height * 0.85
                    and obj.get("size", 0) >= 9.5
                    and "Bold" in str(obj.get("fontname", ""))
                )
            )
            for table in clean_page.extract_tables() or []:
                table_data_start = 2
                nota_before_valid = False
                for row in table:
                    if not row or len(row) < 7:
                        continue
                    if _is_main_header_row(row):
                        head_two = " ".join(_clean_cell(c).lower() for c in row[:2])
                        if "assembly segment" in head_two or "assembly segments" in head_two:
                            saw_segment_summary_only = True
                        table_data_start = (
                            2
                            if (
                                len(row) > 1
                                and (row[1] is None or "polling" in _clean_cell(row[1]).lower() or "segment" in _clean_cell(row[1]).lower())
                            )
                            else 1
                        )
                        tail_hdr = " ".join(_clean_cell(c).lower() for c in row[-5:])
                        nota_before_valid = "nota" not in tail_hdr and "a t o n" not in tail_hdr
                        continue
                    if _is_candidate_header_row(row, table_data_start):
                        if not candidates:
                            candidates = [_clean_cell(c) for c in row[table_data_start:-5]]
                        continue
                    label_raw = _clean_cell(row[0])
                    if not label_raw or all(_clean_cell(c) == "" for c in row[1:]):
                        continue
                    if _is_placeholder_row(row, table_data_start):
                        continue
                    if not candidates:
                        raise Form20ParseError(f"Encountered data row before candidate headers in {pdf_path.name}")

                    if len(row) == 1 + len(candidates) + 5:
                        row_data_start = 1
                    elif len(row) == 2 + len(candidates) + 5:
                        row_data_start = 2
                    else:
                        raise Form20ParseError(f"Column count mismatch in row {label_raw!r}")

                    if label_raw == "1" and len(candidates) >= 3:
                        if [_clean_cell(c) for c in row[row_data_start : row_data_start + 3]] == ["2", "3", "4"]:
                            continue

                    cand_votes = {
                        cand: _parse_int(cell, field_name=f"{label_raw}:{cand}")
                        for cand, cell in zip(candidates, row[row_data_start : row_data_start + len(candidates)])
                    }
                    tail = row[row_data_start + len(candidates) :]
                    if nota_before_valid:
                        nota, tv, rej, tot, tend = (_parse_int(tail[i], field_name=f"{label_raw}:{i}") for i in range(5))
                    else:
                        tv, rej, nota, tot, tend = (_parse_int(tail[i], field_name=f"{label_raw}:{i}") for i in range(5))

                    if re.fullmatch(r"\d+[A-Za-z]?", label_raw):
                        station = _clean_cell(row[1]) if row_data_start == 2 else label_raw
                        booths.append(BoothVoteRow(label_raw, station or label_raw, cand_votes, tv, rej, nota, tot, tend))
                    else:
                        norm = _normalize_summary_label(label_raw)
                        summaries[norm] = SummaryVoteRow(norm, cand_votes, tv, rej, nota, tot, tend)

    if not booths:
        if saw_segment_summary_only:
            raise NonForm20PDFError(f"{pdf_path.name} is an assembly-segment summary (not booth-wise Form 20)")
        raise Form20ParseError(f"No polling-station rows extracted from {pdf_path.name}")

    return Form20Constituency(pdf_path.name, constituency_name, total_electors, candidates, booths, summaries)


def _install_vlm_deps() -> None:
    for pkg in ("transformers", "accelerate", "bitsandbytes", "qwen-vl-utils"):
        mod = pkg.replace("-", "_")
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


class VLMExtractorBackend:
    """Key-free VLM/OCR backend with Qwen4-35B-A3B -> Qwen3-VL-8B -> PaddleOCR fallback."""

    def __init__(self, *, skip_model_load: bool = False) -> None:
        self.skip_model_load = skip_model_load
        self.backend_name = "none"
        self.model = None
        self.processor = None
        self.paddle_ocr = None
        self.ollama_model: str | None = None
        self.openrouter_key: str | None = None
        self.openrouter_models: list[str] = []
        self._or_model_idx = 0
        if not skip_model_load:
            self._init_backend()

    def _try_load_hf_vlm(self, model_id: str, *, offload_cpu: bool) -> bool:
        try:
            _install_vlm_deps()
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            max_mem = {0: "14GiB", "cpu": "24GiB"} if offload_cpu else {0: "14GiB"}
            print(f"Attempting to load {model_id} (4-bit, offload_cpu={offload_cpu})...")
            self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                quantization_config=bnb_cfg,
                device_map="auto",
                max_memory=max_mem,
                trust_remote_code=True,
            )
            self.backend_name = model_id
            print(f"Loaded VLM backend: {model_id}")
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"Could not load {model_id}: {type(exc).__name__}: {exc}")
            self.model = None
            self.processor = None
            return False

    def _try_load_paddleocr(self) -> bool:
        try:
            os.environ.setdefault("FLAGS_enable_pir_api", "0")
            os.environ.setdefault("FLAGS_enable_pir_in_executor", "0")
            for pkg in ("paddlepaddle", "paddleocr"):
                try:
                    __import__("paddle" if pkg == "paddlepaddle" else pkg)
                except ImportError:
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]

            last_exc: Exception | None = None
            for kwargs in (
                {
                    "ocr_version": "PP-OCRv4",
                    "use_doc_orientation_classify": False,
                    "use_doc_unwarping": False,
                    "use_textline_orientation": False,
                    "enable_mkldnn": False,
                    "lang": "en",
                },
                {"ocr_version": "PP-OCRv4", "use_textline_orientation": False, "enable_mkldnn": False, "lang": "en"},
                {"use_textline_orientation": False, "lang": "en", "enable_mkldnn": False},
                {"lang": "en", "enable_mkldnn": False},
                {"lang": "en"},
                {"use_angle_cls": False, "lang": "en"},
            ):
                try:
                    self.paddle_ocr = PaddleOCR(**kwargs)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
            if self.paddle_ocr is None:
                raise last_exc or RuntimeError("PaddleOCR initialization failed")
            if self.backend_name == "none":
                self.backend_name = "PP-OCRv4_mobile"
            print("Loaded PP-OCRv4_mobile backend (CPU)")
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"Could not load PaddleOCR: {type(exc).__name__}: {exc}")
            return False

    def _try_init_openrouter(self) -> bool:
        key = _get_openrouter_key()
        if not key:
            return False
        models = list(OPENROUTER_FREE_VISION_MODELS)
        try:
            resp = requests.get("https://openrouter.ai/api/v1/models", timeout=20)
            if resp.status_code == 200:
                live = [
                    m["id"]
                    for m in resp.json().get("data", [])
                    if ":free" in m.get("id", "") and "image" in (m.get("architecture") or {}).get("input_modalities", [])
                ]
                for mid in live:
                    if mid not in models:
                        models.append(mid)
        except Exception:  # noqa: BLE001
            pass
        if not models:
            return False
        self.openrouter_key = key
        self.openrouter_models = models
        self.backend_name = f"OpenRouter:{models[0]}"
        print(f"Initialized OpenRouter free-tier vision backend ({len(models)} :free models available, primary={models[0]})")
        return True

    def _try_init_ollama(self) -> bool:
        try:
            if shutil.which("ollama") is None:
                print("Installing Ollama CLI in container...")
                subprocess.check_call(["sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh"])
            ready = False
            try:
                if requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2).status_code == 200:
                    ready = True
            except Exception:  # noqa: BLE001
                ready = False
            if not ready:
                subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                for _ in range(30):
                    try:
                        if requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2).status_code == 200:
                            ready = True
                            break
                    except Exception:  # noqa: BLE001
                        pass
                    time.sleep(1.0)
            if not ready:
                raise RuntimeError("Ollama server failed to start within 30s")
            tags = [m.get("name", "") for m in requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10).json().get("models", [])]
            if not any(t == OLLAMA_MODEL or t.startswith(f"{OLLAMA_MODEL}:") for t in tags):
                print(f"Pulling Ollama model: {OLLAMA_MODEL}...")
                subprocess.check_call(["ollama", "pull", OLLAMA_MODEL])
            self.ollama_model = OLLAMA_MODEL
            self.backend_name = f"Ollama:{OLLAMA_MODEL}"
            print(f"Loaded Ollama CPU vision backend: {OLLAMA_MODEL}")
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"Could not initialize Ollama ({OLLAMA_MODEL}): {type(exc).__name__}: {exc}")
            self.ollama_model = None
            return False

    def _init_backend(self) -> None:
        has_cuda = False
        try:
            import torch

            has_cuda = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            has_cuda = False

        if has_cuda:
            if self._try_load_hf_vlm(PRIMARY_VLM_ID, offload_cpu=True):
                return
            if self._try_load_hf_vlm(FALLBACK_VLM_ID, offload_cpu=False):
                return
        if self._try_init_ollama():
            return
        print("Falling back to PP-OCRv4_mobile CPU backend.")
        self._try_load_paddleocr()

    def _fallback_from_slow_primary(self) -> None:
        if self.backend_name == PRIMARY_VLM_ID:
            print(f"{PRIMARY_VLM_ID} exceeded per-page time budget; falling back to {FALLBACK_VLM_ID}...")
            self.model = None
            self.processor = None
            if not self._try_load_hf_vlm(FALLBACK_VLM_ID, offload_cpu=False):
                self._try_load_paddleocr()

    def extract_page_ocr_words(self, pil_img: object) -> list[OcrWord]:
        if self.paddle_ocr is None:
            raise ScannedPDFError("PaddleOCR backend is not initialized")
        import numpy as np

        img_arr = np.array(pil_img)
        if hasattr(self.paddle_ocr, "predict"):
            res = self.paddle_ocr.predict(img_arr)
        else:
            try:
                res = self.paddle_ocr.ocr(img_arr, cls=True)
            except TypeError:
                res = self.paddle_ocr.ocr(img_arr)
        return _paddle_res_to_ocr_words(res)

    def extract_page_json(self, pil_img: object) -> dict[str, object]:
        if self.ollama_model:
            img = pil_img.copy()  # type: ignore[attr-defined]
            if max(img.size) > 1400:
                img.thumbnail((1400, 1400))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            payload = {
                "model": self.ollama_model,
                "prompt": VLM_FORM20_PROMPT,
                "images": [b64],
                "stream": False,
                "options": {"temperature": 0, "num_predict": 4096},
            }
            resp = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=180)
            if resp.status_code != 200:
                raise ScannedPDFError(f"Ollama HTTP {resp.status_code}: {resp.text[:160]}")
            raw_out = str(resp.json().get("response", "")).strip()
            m = re.search(r"\{.*\}", raw_out, re.DOTALL)
            if not m:
                raise ScannedPDFError(f"Ollama:{self.ollama_model} returned non-JSON")
            return json.loads(m.group(0))

        if self.openrouter_key and self.openrouter_models:
            img = pil_img.copy()  # type: ignore[attr-defined]
            if max(img.size) > 1600:
                img.thumbnail((1600, 1600))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            headers = {
                "Authorization": f"Bearer {self.openrouter_key}",
                "Content-Type": "application/json",
            }
            last_err = ""
            for attempt in range(MAX_RETRIES):
                model_id = self.openrouter_models[(self._or_model_idx + attempt) % len(self.openrouter_models)]
                payload = {
                    "model": model_id,
                    "temperature": 0,
                    "max_tokens": 4096,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": VLM_FORM20_PROMPT},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            ],
                        }
                    ],
                }
                try:
                    resp = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=90)
                    if resp.status_code == 200:
                        content = resp.json()["choices"][0]["message"]["content"]
                        if isinstance(content, list):
                            raw_out = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict)).strip()
                        else:
                            raw_out = str(content).strip()
                        m = re.search(r"\{.*\}", raw_out, re.DOTALL)
                        if not m:
                            last_err = f"{model_id} returned non-JSON"
                            continue
                        self.backend_name = f"OpenRouter:{model_id}"
                        self._or_model_idx = self.openrouter_models.index(model_id)
                        return json.loads(m.group(0))
                    last_err = f"{model_id} HTTP {resp.status_code}: {resp.text[:160]}"
                    if resp.status_code in (429, 502, 503):
                        time.sleep(min(8.0, 1.5 * (attempt + 1)))
                except Exception as exc:  # noqa: BLE001
                    last_err = f"{model_id} {type(exc).__name__}: {exc}"
            raise ScannedPDFError(f"OpenRouter :free failed after {MAX_RETRIES} attempts ({last_err})")

        if self.model is not None and self.processor is not None:
            t0 = time.monotonic()
            messages = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": VLM_FORM20_PROMPT}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[pil_img], padding=True, return_tensors="pt").to(self.model.device)
            out_ids = self.model.generate(**inputs, max_new_tokens=2048, do_sample=False)
            gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
            raw_out = self.processor.decode(gen_ids, skip_special_tokens=True).strip()
            if time.monotonic() - t0 > MAX_VLM_PAGE_SECONDS:
                self._fallback_from_slow_primary()
            m = re.search(r"\{.*\}", raw_out, re.DOTALL)
            if not m:
                raise ScannedPDFError(f"{self.backend_name} did not return JSON")
            return json.loads(m.group(0))

        raise ScannedPDFError("No VLM backend available for JSON extraction")


@dataclass
class OcrWord:
    """Single OCR word/token with pixel bounding box."""

    text: str
    left: int
    top: int
    width: int
    height: int

    @property
    def x_center(self) -> float:
        return self.left + self.width / 2.0

    @property
    def y_center(self) -> float:
        return self.top + self.height / 2.0


def _split_box_tokens(text: str, left: int, top: int, width: int, height: int) -> list[OcrWord]:
    """Split multi-token OCR boxes horizontally so adjacent numbers align to distinct columns."""
    tokens = [t for t in text.split() if t]
    if not tokens:
        return []
    if len(tokens) == 1:
        return [OcrWord(text=tokens[0], left=left, top=top, width=max(1, width), height=max(1, height))]
    total_chars = max(1, sum(len(t) for t in tokens))
    words: list[OcrWord] = []
    cursor = float(left)
    for tok in tokens:
        tok_w = max(1.0, width * (len(tok) / total_chars))
        words.append(OcrWord(text=tok, left=int(round(cursor)), top=top, width=int(round(tok_w)), height=max(1, height)))
        cursor += tok_w
    return words


def _paddle_res_to_ocr_words(res: object) -> list[OcrWord]:
    """Convert PaddleOCR v2/v3 output into OcrWord bounding boxes."""
    words: list[OcrWord] = []
    if not res:
        return words

    # PaddleOCR v3 dict-like / OCRResult items: [{"dt_polys": ..., "rec_texts": ...}, ...]
    res_list = list(res) if not isinstance(res, list) else res
    if res_list and hasattr(res_list[0], "get"):
        for item in res_list:
            payload = item.get("res") if isinstance(item.get("res"), dict) else item
            texts = payload.get("rec_texts") or []
            polys = payload.get("rec_polys") or payload.get("dt_polys") or []
            for poly, text in zip(polys, texts):
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                left, top = int(round(min(xs))), int(round(min(ys)))
                width, height = max(1, int(round(max(xs) - left))), max(1, int(round(max(ys) - top)))
                words.extend(_split_box_tokens(str(text), left, top, width, height))
        return words

    # PaddleOCR v2 nested list: [[[poly, (text, conf)], ...]]
    for page_res in res if isinstance(res, list) else []:
        if not page_res:
            continue
        for entry in page_res:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            poly, rec = entry[0], entry[1]
            text = rec[0] if isinstance(rec, (list, tuple)) and rec else str(rec)
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            left, top = int(round(min(xs))), int(round(min(ys)))
            width, height = max(1, int(round(max(xs) - left))), max(1, int(round(max(ys) - top)))
            words.extend(_split_box_tokens(str(text), left, top, width, height))
    return words


def _group_ocr_words_into_rows(words: list[OcrWord]) -> list[list[OcrWord]]:
    """Group OCR words into horizontal rows using median word height tolerance."""
    if not words:
        return []
    heights = [w.height for w in words if w.height > 0]
    y_tol = max(8.0, 0.55 * (median(heights) if heights else 16.0))
    sorted_words = sorted(words, key=lambda w: (w.y_center, w.left))
    rows: list[list[OcrWord]] = []
    current_row: list[OcrWord] = [sorted_words[0]]
    current_y = sorted_words[0].y_center

    for w in sorted_words[1:]:
        if abs(w.y_center - current_y) <= y_tol:
            current_row.append(w)
            current_y = sum(x.y_center for x in current_row) / len(current_row)
        else:
            rows.append(sorted(current_row, key=lambda x: x.left))
            current_row = [w]
            current_y = w.y_center
    if current_row:
        rows.append(sorted(current_row, key=lambda x: x.left))
    return rows


def _is_ocr_numeric_token(text: str) -> bool:
    cleaned = text.replace(",", "").strip()
    return cleaned.lower() in ZERO_TOKENS or bool(re.fullmatch(r"\d+", cleaned))


def parse_ocr_word_pages(pdf_path: Path, pages_words: list[list[OcrWord]]) -> Form20Constituency:
    """Align OCR word bounding boxes into Form 20 columns and parse booths/summaries."""
    page_rows = [_group_ocr_words_into_rows(words) for words in pages_words]
    full_text = "\n".join(" ".join(w.text for w in row) for rows in page_rows for row in rows)
    upper_text = full_text.upper()
    if "FORM 20" not in upper_text and "FINAL RESULT SHEET" not in upper_text:
        raise ScannedPDFError(f"{pdf_path.name} OCR text did not match Form 20 header")

    constituency_name, total_electors = _extract_metadata(full_text)

    raw_booth_rows: list[tuple[str, str, list[OcrWord]]] = []
    raw_summary_rows: list[tuple[str, list[OcrWord]]] = []
    for rows in page_rows:
        for row in rows:
            if len(row) < 8:
                continue
            row_text = " ".join(w.text for w in row)
            low = row_text.lower()
            if "total" in low and any(k in low for k in ("evm", "postal", "polled")):
                num_words = [w for w in row if _is_ocr_numeric_token(w.text)]
                if len(num_words) >= 7:
                    raw_summary_rows.append((_normalize_summary_label(row_text), num_words))
                continue

            first_tok = row[0].text.strip()
            if re.fullmatch(r"\d+[A-Za-z]?", first_tok):
                rest_nums = [w for w in row[1:] if _is_ocr_numeric_token(w.text)]
                if rest_nums and rest_nums[0].text.strip() == first_tok and len(rest_nums) >= 8:
                    station_tok = rest_nums[0].text.strip()
                    val_words = rest_nums[1:]
                else:
                    station_tok = first_tok
                    val_words = rest_nums
                if len(val_words) >= 7:
                    raw_booth_rows.append((first_tok, station_tok, val_words))

    if not raw_booth_rows:
        raise ScannedPDFError(
            f"{pdf_path.name} OCR extracted {len(pages_words)} pages (ac={constituency_name}); "
            "no aligned booth rows detected"
        )

    width_counts: dict[int, int] = {}
    for _, _, vals in raw_booth_rows:
        width_counts[len(vals)] = width_counts.get(len(vals), 0) + 1
    target_cols = max(width_counts, key=lambda k: width_counts[k])
    if target_cols < 6:
        raise ScannedPDFError(f"{pdf_path.name} OCR detected too few numeric columns ({target_cols})")

    col_xs: list[list[float]] = [[] for _ in range(target_cols)]
    for _, _, vals in raw_booth_rows:
        if len(vals) == target_cols:
            for ci, w in enumerate(vals):
                col_xs[ci].append(w.x_center)
    col_centers = [median(xs) for xs in col_xs if xs]
    if len(col_centers) != target_cols:
        raise ScannedPDFError(f"{pdf_path.name} OCR column centers incomplete")

    num_candidates = target_cols - 5
    candidates = [f"Candidate_{i}" for i in range(1, num_candidates + 1)]

    def _align_values(val_words: list[OcrWord]) -> list[int]:
        slots: list[int | None] = [None] * target_cols
        for w in val_words:
            nearest = min(range(target_cols), key=lambda ci: abs(w.x_center - col_centers[ci]))
            if slots[nearest] is None:
                slots[nearest] = _parse_int(w.text, field_name="ocr_cell")
        return [0 if v is None else v for v in slots]

    booths: list[BoothVoteRow] = []
    for serial_no, station, val_words in raw_booth_rows:
        nums = _align_values(val_words)
        cand_votes = dict(zip(candidates, nums[:num_candidates]))
        tv, rej, nota, tot, tend = nums[num_candidates:]
        booths.append(BoothVoteRow(serial_no, station, cand_votes, tv, rej, nota, tot, tend))

    summaries: dict[str, SummaryVoteRow] = {}
    for label, val_words in raw_summary_rows:
        nums = _align_values(val_words)
        cand_votes = dict(zip(candidates, nums[:num_candidates]))
        tv, rej, nota, tot, tend = nums[num_candidates:]
        summaries[label] = SummaryVoteRow(label, cand_votes, tv, rej, nota, tot, tend)

    return Form20Constituency(
        source_pdf=pdf_path.name,
        constituency_name=constituency_name,
        total_electors=total_electors,
        candidates=candidates,
        booths=booths,
        summaries=summaries,
    )


def parse_vlm_page_dicts(pdf_name: str, page_dicts: list[dict[str, object]]) -> Form20Constituency:
    """Merge per-page VLM JSON extractions into Form20Constituency for Gate 1."""
    if not page_dicts:
        raise ScannedPDFError(f"No VLM pages extracted for {pdf_name}")

    constituency_name = str(page_dicts[0].get("constituency_name") or "UNKNOWN")
    total_electors_raw = page_dicts[0].get("total_electors")
    total_electors = _parse_int(total_electors_raw, field_name="total_electors") if total_electors_raw is not None else None
    candidates = [str(c).strip() for c in (page_dicts[0].get("candidates") or []) if str(c).strip()]
    if not candidates:
        raise ScannedPDFError(f"VLM returned no candidate columns for {pdf_name}")

    booths: list[BoothVoteRow] = []
    summaries: dict[str, SummaryVoteRow] = {}
    for p_dict in page_dicts:
        for b in p_dict.get("booths") or []:
            votes = [_parse_int(v, field_name="vlm_vote") for v in b.get("votes", [])]
            if len(votes) != len(candidates):
                raise Form20ParseError(f"VLM booth vote count {len(votes)} != {len(candidates)} candidates")
            booths.append(
                BoothVoteRow(
                    serial_no=str(b.get("serial_no", "")),
                    polling_station=str(b.get("polling_station", "")),
                    candidate_votes=dict(zip(candidates, votes)),
                    total_valid_votes=_parse_int(b.get("total_valid_votes"), field_name="tv"),
                    rejected_votes=_parse_int(b.get("rejected_votes"), field_name="rej"),
                    nota=_parse_int(b.get("nota"), field_name="nota"),
                    total_votes=_parse_int(b.get("total_votes"), field_name="tot"),
                    tendered_votes=_parse_int(b.get("tendered_votes", 0), field_name="tend"),
                )
            )
        for s in p_dict.get("summaries") or []:
            votes = [_parse_int(v, field_name="vlm_sum_vote") for v in s.get("votes", [])]
            if len(votes) != len(candidates):
                continue
            norm = _normalize_summary_label(str(s.get("label", "")))
            summaries[norm] = SummaryVoteRow(
                label=norm,
                candidate_votes=dict(zip(candidates, votes)),
                total_valid_votes=_parse_int(s.get("total_valid_votes"), field_name="sum_tv"),
                rejected_votes=_parse_int(s.get("rejected_votes"), field_name="sum_rej"),
                nota=_parse_int(s.get("nota"), field_name="sum_nota"),
                total_votes=_parse_int(s.get("total_votes"), field_name="sum_tot"),
                tendered_votes=_parse_int(s.get("tendered_votes", 0), field_name="sum_tend"),
            )

    if not booths:
        raise ScannedPDFError(f"VLM extracted 0 booths for {pdf_name}")
    return Form20Constituency(pdf_name, constituency_name, total_electors, candidates, booths, summaries)


def extract_form20_with_vlm(pdf_path: Path, backend: VLMExtractorBackend) -> Form20Constituency:
    import pypdfium2 as pdfium  # type: ignore[import-not-found]

    doc = pdfium.PdfDocument(str(pdf_path))
    if backend.paddle_ocr is not None and not backend.ollama_model and backend.model is None:
        pages_words = [
            backend.extract_page_ocr_words(page.render(scale=1.8).to_pil().convert("RGB"))
            for page in doc
        ]
        return parse_ocr_word_pages(pdf_path, pages_words)

    page_dicts: list[dict[str, object]] = []
    non_form20_head = 0
    for idx, page in enumerate(doc):
        pil_img = page.render(scale=1.8).to_pil().convert("RGB")
        try:
            p_dict = backend.extract_page_json(pil_img)
        except Exception as exc:  # noqa: BLE001
            if not backend.skip_model_load and (backend.paddle_ocr is not None or backend._try_load_paddleocr()):
                pages_words = [
                    backend.extract_page_ocr_words(p.render(scale=1.8).to_pil().convert("RGB"))
                    for p in doc
                ]
                return parse_ocr_word_pages(pdf_path, pages_words)
            raise ScannedPDFError(str(exc)) from exc
        if p_dict.get("non_form20"):
            if idx < 2:
                non_form20_head += 1
            if idx == 1 and non_form20_head == 2:
                raise NonForm20PDFError(f"{pdf_path.name} flagged non-Form 20 on first 2 pages")
            continue
        page_dicts.append(p_dict)
    if not page_dicts:
        raise NonForm20PDFError(f"{pdf_path.name} flagged non-Form 20 on all pages")
    return parse_vlm_page_dicts(pdf_path.name, page_dicts)


def export_form20_outputs(parsed: Form20Constituency, out_dir: Path, *, stem: str | None = None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = stem or Path(parsed.source_pdf).stem
    csv_path = out_dir / f"{base}_booths.csv"
    json_path = out_dir / f"{base}_summary.json"
    fieldnames = ["serial_no", "polling_station", *parsed.candidates, "total_valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for b in parsed.booths:
            writer.writerow({"serial_no": b.serial_no, "polling_station": b.polling_station, **b.candidate_votes, "total_valid_votes": b.total_valid_votes, "rejected_votes": b.rejected_votes, "nota": b.nota, "total_votes": b.total_votes, "tendered_votes": b.tendered_votes})
    json_path.write_text(json.dumps(asdict(parsed), indent=2), encoding="utf-8")
    return csv_path, json_path


def validate_form20_checksums(parsed: Form20Constituency) -> None:
    assert parsed.booths, "Parsed Form 20 must contain at least one booth row"
    for b in parsed.booths:
        for val in (*b.candidate_votes.values(), b.total_valid_votes, b.rejected_votes, b.nota, b.total_votes, b.tendered_votes):
            assert isinstance(val, int) and not isinstance(val, bool) and not math.isnan(val) and val >= 0
        assert sum(b.candidate_votes.values()) == b.total_valid_votes
        assert b.total_valid_votes + b.rejected_votes + b.nota == b.total_votes
        if parsed.total_electors is not None:
            assert b.total_votes <= parsed.total_electors
    evm = parsed.summaries.get("Total EVM Votes") or parsed.summaries.get("Total Votes Polled")
    assert evm is not None, "Missing 'Total EVM Votes' or 'Total Votes Polled' summary row"
    for cand in parsed.candidates:
        assert sum(b.candidate_votes[cand] for b in parsed.booths) == evm.candidate_votes[cand]
    assert sum(b.total_valid_votes for b in parsed.booths) == evm.total_valid_votes
    assert sum(b.rejected_votes for b in parsed.booths) == evm.rejected_votes
    assert sum(b.nota for b in parsed.booths) == evm.nota
    assert sum(b.total_votes for b in parsed.booths) == evm.total_votes
    assert sum(b.tendered_votes for b in parsed.booths) == evm.tendered_votes


def _find_kaggle_input(filename: str) -> Path | None:
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    direct = root / "mh-raw-data" / filename
    if direct.exists():
        return direct
    matches = list(root.rglob(filename))
    return matches[0] if matches else None


def _get_hf_token() -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            return token.strip()
    except Exception:  # noqa: BLE001
        pass
    if os.getenv("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    fallback_path = _find_kaggle_input("hf_token.txt")
    if fallback_path is not None:
        return fallback_path.read_text(encoding="utf-8").strip()
    return None


def _get_openrouter_key() -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        token = UserSecretsClient().get_secret("OPENROUTER_API_KEY")
        if token and token.strip():
            return token.strip()
    except Exception:  # noqa: BLE001
        pass
    if os.getenv("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    fallback_path = _find_kaggle_input("openrouter_api_key.txt")
    if fallback_path is not None:
        txt = fallback_path.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    local_dev = Path("states/maharashtra/data/raw/openrouter_api_key.txt")
    if local_dev.exists():
        txt = local_dev.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return None


def _download_pdf(url: str, dest_path: Path, max_retries: int = MAX_RETRIES) -> None:
    last_err = ""
    for _ in range(min(max_retries, MAX_RETRIES)):
        try:
            resp = requests.get(url, timeout=30, verify=False, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 200:
                dest_path.write_bytes(resp.content)
                return
            last_err = f"HTTP {resp.status_code}"
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise RuntimeError(last_err)
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"Download failed after {max_retries} attempts ({last_err})")


def _commit_ops(api: HfApi, ops: list[object], commit_message: str, *, dry_run: bool) -> None:
    if not ops:
        return
    if dry_run:
        print(f"[DRY-RUN] Would commit {len(ops)} HF operations: {commit_message}")
        ops.clear()
        return
    api.create_commit(repo_id=HF_REPO_ID, repo_type="dataset", operations=ops, commit_message=commit_message)
    print(f"Committed {len(ops)} operations to {HF_REPO_ID}")
    ops.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Key-free Kaggle T4 VLM recovery runner for Maharashtra Form 20.")
    parser.add_argument("--limit", type=int, default=BATCH_CHUNK_SIZE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-model-load", action="store_true")
    args = parser.parse_args()

    start_time = time.monotonic()
    api = HfApi(token=_get_hf_token())

    repo_files = api.list_repo_files(repo_id=HF_REPO_ID, repo_type="dataset")
    if VLM_SENTINEL_PATH in repo_files and not args.dry_run:
        print(f"Sentinel {VLM_SENTINEL_PATH} already exists; exiting cleanly.")
        return

    prefix = f"{FORM20_REPO_PREFIX}/"
    passed_stems = {f[len(prefix) : -len("_booths.csv")] for f in repo_files if f.startswith(prefix) and f.endswith("_booths.csv")}
    error_files = [f for f in repo_files if f.startswith(prefix) and f.endswith("_error.json")]

    vlm_queue: list[tuple[str, str, str]] = []
    if error_files:
        snap_dir = Path(api.snapshot_download(repo_id=HF_REPO_ID, repo_type="dataset", allow_patterns=[f"{prefix}*_error.json"]))
        for err_local in sorted((snap_dir / FORM20_REPO_PREFIX).glob("*_error.json")):
            err_data = json.loads(err_local.read_text(encoding="utf-8"))
            stem = err_data.get("stem", "")
            cat = err_data.get("category", "")
            if not stem or stem in passed_stems:
                continue
            prev_err = str(err_data.get("error", ""))
            if (
                err_data.get("vlm_attempted")
                and err_data.get("vlm_backend") not in (None, "", "none")
                and "ConvertPirAttribute2RuntimeAttribute" not in prev_err
                and "HTTP 429" not in prev_err
                and "OpenRouter :free failed" not in prev_err
            ):
                continue
            if cat in ("scanned_ocr_needed", "failed"):
                vlm_queue.append((stem, err_data["url"], cat))

    print(f"VLM recovery queue: {len(vlm_queue)} (passed={len(passed_stems)}, total_errors={len(error_files)})")

    backend = VLMExtractorBackend(skip_model_load=args.skip_model_load)
    counts = {"passed_gate1": 0, "non_form20": 0, "vlm_unaligned": 0, "failed": 0}
    total_processed = 0

    with tempfile.TemporaryDirectory(prefix="f20_vlm_") as tmp:
        work_dir = Path(tmp)
        pdf_dir = work_dir / "pdfs"
        out_dir = work_dir / "out"
        pdf_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        idx = 0
        while idx < len(vlm_queue):
            if time.monotonic() - start_time >= MAX_RUNTIME_SECONDS:
                print("Reached 10.5h runtime guard; exiting cleanly so next run resumes.")
                return

            chunk = vlm_queue[idx : idx + args.limit]
            idx += len(chunk)
            ops: list[object] = []

            for c_i, (stem, url, prev_cat) in enumerate(chunk, start=1):
                if time.monotonic() - start_time >= MAX_RUNTIME_SECONDS:
                    break
                pdf_path = pdf_dir / f"{stem}.pdf"
                utc_now = datetime.now(timezone.utc).isoformat()
                try:
                    _download_pdf(url, pdf_path, max_retries=MAX_RETRIES)
                    try:
                        parsed = parse_digital_form20_pdf(pdf_path)
                    except (ScannedPDFError, Form20ParseError):
                        parsed = extract_form20_with_vlm(pdf_path, backend)

                    validate_form20_checksums(parsed)
                    csv_path, json_path = export_form20_outputs(parsed, out_dir, stem=stem)
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{csv_path.name}", path_or_fileobj=str(csv_path)))
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{json_path.name}", path_or_fileobj=str(json_path)))
                    ops.append(CommitOperationDelete(path_in_repo=f"{prefix}{stem}_error.json"))
                    counts["passed_gate1"] += 1
                    print(f"[{idx - len(chunk) + c_i}/{len(vlm_queue)}] PASS {stem} ({len(parsed.booths)} booths)")
                except NonForm20PDFError as exc:
                    counts["non_form20"] += 1
                    err_path = out_dir / f"{stem}_error.json"
                    err_path.write_text(json.dumps({"stem": stem, "url": url, "category": "non_form20", "vlm_attempted": True, "vlm_backend": backend.backend_name, "error": str(exc), "timestamp_utc": utc_now}, indent=2), encoding="utf-8")
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path)))
                except ScannedPDFError as exc:
                    counts["vlm_unaligned"] += 1
                    err_path = out_dir / f"{stem}_error.json"
                    err_path.write_text(json.dumps({"stem": stem, "url": url, "category": prev_cat, "vlm_attempted": True, "vlm_backend": backend.backend_name, "error": str(exc), "timestamp_utc": utc_now}, indent=2), encoding="utf-8")
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path)))
                except Exception as exc:  # noqa: BLE001
                    counts["failed"] += 1
                    err_path = out_dir / f"{stem}_error.json"
                    err_path.write_text(json.dumps({"stem": stem, "url": url, "category": prev_cat, "vlm_attempted": True, "vlm_backend": backend.backend_name, "error": f"{type(exc).__name__}: {exc}", "timestamp_utc": utc_now}, indent=2), encoding="utf-8")
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path)))
                finally:
                    if pdf_path.exists():
                        pdf_path.unlink()

                total_processed += 1
                if c_i % CHECKPOINT_EVERY == 0:
                    _commit_ops(api, ops, f"VLM checkpoint ({total_processed}/{len(vlm_queue)})", dry_run=args.dry_run)

            _commit_ops(api, ops, f"VLM chunk complete ({total_processed}/{len(vlm_queue)})", dry_run=args.dry_run)
            if args.dry_run:
                break

        utc_now = datetime.now(timezone.utc).isoformat()
        hb_path = out_dir / "maharashtra_heartbeat.txt"
        hb_path.write_text(f"status=vlm_complete\nstate=maharashtra\nvlm_backend={backend.backend_name}\nvlm_processed={total_processed}\ntimestamp_utc={utc_now}\n", encoding="utf-8")
        sentinel_path = out_dir / "FORM20_VLM_COMPLETE.json"
        sentinel_path.write_text(json.dumps({"state": "maharashtra", "vlm_backend": backend.backend_name, "vlm_processed": total_processed, "counts": counts, "completed_utc": utc_now}, indent=2), encoding="utf-8")
        _commit_ops(
            api,
            [
                CommitOperationAdd(path_in_repo=HEARTBEAT_REPO_PATH, path_or_fileobj=str(hb_path)),
                CommitOperationAdd(path_in_repo=VLM_SENTINEL_PATH, path_or_fileobj=str(sentinel_path)),
            ],
            f"Mark Maharashtra Form 20 VLM recovery complete ({utc_now})",
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
