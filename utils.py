"""Shared configuration, prompts, file helpers, Ollama helpers, and text/PDF utilities

Author: Vishal Patel (me_Unpredictable)
Use: utils.py contains the shared configuration, prompts, file helpers, ollama helpers, and text/pdf utilities for the medical case report mining pipeline.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


DEFAULT_MODEL = "llama3.2:1b"
OLLAMA_URL = "http://localhost:11434/api/generate"

FINAL_JSON_NAME = "full_text_reviewed_records.json"

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": DEFAULT_USER_AGENT}
MIN_FULL_TEXT_CHARS = 5000
CHUNK_CHARS = 3000
CHUNK_OVERLAP_CHARS = 350
MAX_HELPFUL_CHUNKS_IN_OUTPUT = 8
OLLAMA_KEEP_ALIVE = "30m"
OLLAMA_CONNECT_TIMEOUT = 10
OLLAMA_READ_TIMEOUT = 90
OLLAMA_NUM_PREDICT = 700
MAX_AGENT_CHUNKS = 8
MAX_AGENT_TIMEOUTS_PER_ARTICLE = 2
GPU_RAM_USE_RATIO = 0.80
NCBI_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_MAX_REQUESTS_PER_SECOND = 3
GOOGLE_PROFILE_DIR = "tmp/google_search_profile"
BOOT_BANNER = r"""
 __  __  ____ ____  __  __    _
|  \/  |/ ___|  _ \|  \/  |  / \
| |\/| | |   | |_) | |\/| | / _ \
| |  | | |___|  _ <| |  | |/ ___ \
|_|  |_|\____|_| \_\_|  |_/_/   \_\

Medical Case Report Mining Agent
MCRMA | PubMed discovery -> full-text review -> verified case reports
"""


# Use: enforce a minimum delay between requests to an external service.
# Args: max_requests_per_second is the allowed request rate; common NCBI value is 3 without an API key.
class RateLimiter:
    # Use: initialise the shared lock and interval for the limiter.
    # Args: max_requests_per_second controls the minimum interval between wait() calls.
    def __init__(self, max_requests_per_second):
        self.min_interval = 1.0 / max_requests_per_second
        self.lock = threading.Lock()
        self.last_request_at = 0.0

    # Use: sleep only as long as needed before the next allowed request.
    # Args: none; timing is tracked internally.
    def wait(self):
        with self.lock:
            now = time.monotonic()
            wait_seconds = self.min_interval - (now - self.last_request_at)
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            self.last_request_at = time.monotonic()

# Use: print the project banner at CLI start.
# Args: none.
def print_boot_banner():
    print(BOOT_BANNER)

# Use: detect NVIDIA GPU VRAM for Ollama option defaults.
# Args: none; returns None when nvidia-smi is unavailable.
def detect_gpu_memory_mb():
    if not shutil.which("nvidia-smi"):
        return None

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None

    if result.returncode != 0:
        return None

    memory_values = []
    for line in result.stdout.splitlines():
        try:
            memory_values.append(int(line.strip()))
        except ValueError:
            continue

    return max(memory_values) if memory_values else None

# Use: build Ollama generation options from GPU capacity and optional CLI overrides.
# Args: gpu_profile_mb forces VRAM budget; num_ctx/num_batch/num_gpu/num_predict/temperature map directly to Ollama options.
def build_ollama_options(
    gpu_profile_mb=None,
    num_ctx=None,
    num_batch=None,
    num_gpu=None,
    num_predict=None,
    temperature=0,
):
    gpu_memory_mb = detect_gpu_memory_mb()
    target_gpu_memory_mb = gpu_profile_mb
    if target_gpu_memory_mb is None:
        target_gpu_memory_mb = int(gpu_memory_mb * GPU_RAM_USE_RATIO) if gpu_memory_mb else 2048

    if target_gpu_memory_mb >= 8192:
        default_num_ctx = 8192
        default_num_batch = 768
    elif target_gpu_memory_mb >= 4096:
        default_num_ctx = 4096
        default_num_batch = 512
    else:
        default_num_ctx = 2048
        default_num_batch = 128

    options = {
        "temperature": temperature,
        "num_ctx": num_ctx if num_ctx is not None else default_num_ctx,
        "num_batch": num_batch if num_batch is not None else default_num_batch,
        "num_gpu": num_gpu if num_gpu is not None else -1,
        "num_predict": num_predict if num_predict is not None else OLLAMA_NUM_PREDICT,
    }

    return {
        "gpu_memory_mb": gpu_memory_mb,
        "gpu_ram_use_ratio": GPU_RAM_USE_RATIO,
        "target_gpu_memory_mb": target_gpu_memory_mb,
        "options": options,
    }

# Use: show the selected Ollama performance settings before review begins.
# Args: profile is the dictionary returned by build_ollama_options().
def print_ollama_performance_profile(profile):
    detected = profile["gpu_memory_mb"]
    detected_text = f"{detected} MB" if detected else "not detected"
    options = profile["options"]
    print("\nOllama performance profile:")
    print(f"Detected GPU memory: {detected_text}")
    print(f"GPU memory budget: about {profile['target_gpu_memory_mb']} MB ({int(profile['gpu_ram_use_ratio'] * 100)}% of detected VRAM when available)")
    print("GPU offload: enabled for all layers Ollama can fit")
    print(f"Ollama URL: {OLLAMA_URL}")
    print(f"Keep alive: {OLLAMA_KEEP_ALIVE}")
    print(f"Connect timeout: {OLLAMA_CONNECT_TIMEOUT}s")
    print(f"Read timeout per chunk: {OLLAMA_READ_TIMEOUT}s")
    print(f"Max chunks per article: {MAX_AGENT_CHUNKS}")
    print(f"Max timeouts per article: {MAX_AGENT_TIMEOUTS_PER_ARTICLE}")
    print("Ollama request options:")
    for key in sorted(options):
        print(f"  {key}: {options[key]}")

# Use: prompt interactively for a non-empty disease name.
# Args: none; used only when --disease is not supplied.
def ask_disease_name():
    while True:
        disease = input("What disease case reports are you looking for? ").strip()
        if disease:
            return disease
        print("Please enter a disease name.")

# Use: resolve CLI model input into a concrete Ollama model name.
# Args: model may be None, "0" for DEFAULT_MODEL, a menu number, or an explicit model name.
def resolve_agent_model(model):
    if model is None:
        return ask_agent_model()

    model = str(model).strip()

    if model in {"", "0"}:
        ensure_ollama_model(DEFAULT_MODEL, quiet=True)
        return DEFAULT_MODEL

    if model.isdigit():
        models = [
            available_model for available_model in list_ollama_models()
            if available_model != DEFAULT_MODEL
        ]
        selected_index = int(model)
        if 1 <= selected_index <= len(models):
            return models[selected_index - 1]

        print("Invalid or unavailable model number from --model.")
        return ask_agent_model()

    available_models = list_ollama_models()
    if available_models and model not in available_models:
        print(f"Model from --model was not found locally: {model}")
        return ask_agent_model()

    return model

# Use: interactively ask which local Ollama model should verify documents.
# Args: none; DEFAULT_MODEL remains option 0.
def ask_agent_model():
    models = [
        model for model in list_ollama_models()
        if model != DEFAULT_MODEL
    ]

    print("\nAvailable Ollama models:")
    print(f"0. {DEFAULT_MODEL} (default)")
    for index, model in enumerate(models, start=1):
        print(f"{index}. {model}")

    choice = input(
        "Which model should verify documents? Enter number or model name [0]: "
    ).strip()

    if not choice or choice == "0":
        ensure_ollama_model(DEFAULT_MODEL, quiet=True)
        return DEFAULT_MODEL

    if choice.isdigit():
        selected_index = int(choice)
        if 1 <= selected_index <= len(models):
            return models[selected_index - 1]

        print("Invalid model number. Using default.")
        ensure_ollama_model(DEFAULT_MODEL, quiet=True)
        return DEFAULT_MODEL

    return choice

# Use: list locally installed Ollama model names.
# Args: none; returns an empty list when Ollama is unavailable.
def list_ollama_models():
    if not shutil.which("ollama"):
        return []

    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception:
        return []

    if result.returncode != 0:
        return []

    models = []
    for line in result.stdout.splitlines()[1:]:
        parts = line.split()
        if parts:
            models.append(parts[0])

    return models

# Use: pull a missing Ollama model when possible.
# Args: model is the model tag; quiet suppresses pull output and warnings.
def ensure_ollama_model(model, quiet=False):
    if model in list_ollama_models():
        return

    if not shutil.which("ollama"):
        if not quiet:
            print(
                "Ollama is not installed or not on PATH. Install Ollama first, then rerun "
                f"this script or choose an available model manually."
            )
        return

    result = subprocess.run(
        ["ollama", "pull", model],
        stdout=subprocess.DEVNULL if quiet else None,
        stderr=subprocess.DEVNULL if quiet else None,
        check=False,
    )
    if result.returncode != 0 and not quiet:
        print(f"Warning: ollama pull failed for {model}. The script will still try to use it.")

# Use: prompt for an integer with a default fallback.
# Args: prompt is shown to the user; default is used for blank or invalid input.
def ask_int(prompt, default):
    value = input(f"{prompt} [{default}]: ").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        print(f"Invalid number. Using {default}.")
        return default

# Use: prompt for the output directory for accepted reports and final JSON.
# Args: disease is used to build the default dataset/<disease> path.
def ask_save_dir(disease):
    default_dir = Path("dataset") / clean_filename(disease.lower().replace(" ", "_"))
    save_dir = input(f"Where do you want to save accepted PDFs/full-text files? [{default_dir}] ").strip()
    path = Path(save_dir) if save_dir else default_dir
    path.mkdir(parents=True, exist_ok=True)
    return path

# Use: choose and create the final output directory.
# Args: disease builds the default when save_dir is None; save_dir can be any path string.
def resolve_save_dir(disease, save_dir):
    if save_dir is None:
        return ask_save_dir(disease)

    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path

# Use: make article titles safe for local filenames.
# Args: text is any title or label; unsafe characters are removed and whitespace becomes underscores.
def clean_filename(text):
    text = re.sub(r"[^\w\s.-]", "", text)
    text = re.sub(r"\s+", "_", text)
    return text[:120].strip("_") or "untitled"

# Use: detect login, paywall, or captcha pages that should not be treated as full text.
# Args: text is visible page text extracted from HTML or a browser.
def is_bad_page(text):
    bad_terms = [
        "sign in",
        "log in",
        "purchase access",
        "rent this article",
        "subscribe",
        "institutional access",
        "access denied",
        "captcha",
        "not a robot",
        "verify you are human",
    ]
    low = text.lower()
    return any(term in low for term in bad_terms)

# Use: convert HTML into readable page text for length checks and review.
# Args: html is raw page source; navigation and script-like elements are removed.
def extract_page_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = soup.get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text)

# Use: download a URL only if it returns PDF content.
# Args: url is fetched with redirects; out_path is the temporary file path to write.
def download_pdf(url, out_path):
    try:
        response = requests.get(url, headers=HEADERS, timeout=40, allow_redirects=True)
        content_type = response.headers.get("content-type", "").lower()
        if response.status_code == 200 and ("pdf" in content_type or response.content[:4] == b"%PDF"):
            out_path.write_bytes(response.content)
            return True, "downloaded"
        return False, f"not_pdf_or_http_{response.status_code}"
    except Exception as exc:
        return False, str(exc)

# Use: extract text from a PDF using available Python libraries or pdftotext.
# Args: pdf_path is a local PDF path; returns an empty string if extraction fails.
def extract_pdf_text(pdf_path):
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except ImportError:
        pass
    except Exception:
        pass

    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(pdf_path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except ImportError:
        pass
    except Exception:
        pass

    if not shutil.which("pdftotext"):
        return ""

    try:
        with tempfile.NamedTemporaryFile(suffix=".txt") as tmp:
            result = subprocess.run(
                ["pdftotext", "-layout", str(pdf_path), tmp.name],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if result.returncode != 0:
                return ""
            return Path(tmp.name).read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return ""

# Use: save a full-text HTML page as PDF through Playwright.
# Args: page is a Playwright page; url is rendered; out_path is the PDF destination.
def render_html_to_pdf(page, url, out_path):
    try:
        if page is None:
            return False, "playwright_not_installed"

        page.goto(url, wait_until="networkidle", timeout=60000)
        text = page.locator("body").inner_text(timeout=10000)

        if is_bad_page(text):
            return False, "paywall_login_or_captcha"
        if len(text) < MIN_FULL_TEXT_CHARS:
            return False, "insufficient_full_text"

        page.pdf(path=str(out_path), format="A4", print_background=True)
        return True, text

    except Exception as exc:
        return False, str(exc)

# Use: show a small terminal spinner around slower work.
# Args: message is the text shown beside the spinner.
@contextmanager
def spinner_status(message):
    done = threading.Event()

    # Use: animate spinner frames until the surrounding context finishes.
    # Args: none; reads the shared done event.
    def animate():
        frames = "|/-\\"
        index = 0
        while not done.is_set():
            sys.stdout.write(f"\r{message} {frames[index % len(frames)]}")
            sys.stdout.flush()
            index += 1
            time.sleep(0.12)
        sys.stdout.write(f"\r{message} done\n")
        sys.stdout.flush()

    thread = threading.Thread(target=animate, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()

# Use: split long full text into overlapping review chunks.
# Args: text is article text; chunk_size and overlap default to CHUNK_CHARS/CHUNK_OVERLAP_CHARS and can be CLI-overridden.
def chunk_text(text, chunk_size=CHUNK_CHARS, overlap=CHUNK_OVERLAP_CHARS):
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]

        if end < len(text):
            split_at = max(chunk.rfind("\n\n"), chunk.rfind(". "))
            if split_at > chunk_size * 0.6:
                end = start + split_at + 1
                chunk = text[start:end]

        chunks.append(chunk.strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return [chunk for chunk in chunks if chunk]

# Use: choose a representative subset of chunks for the agent.
# Args: chunks is the full chunk list; max_chunks defaults to MAX_AGENT_CHUNKS, with <=0 meaning no limit.
def select_agent_chunks(chunks, max_chunks=MAX_AGENT_CHUNKS):
    if not max_chunks or max_chunks <= 0 or len(chunks) <= max_chunks:
        return chunks

    if max_chunks <= 3:
        return chunks[:max_chunks]

    selected_indexes = {0, 1, len(chunks) - 1}
    remaining = max_chunks - len(selected_indexes)
    if remaining > 0:
        middle_indexes = list(range(2, len(chunks) - 1))
        if middle_indexes:
            step = max(1, len(middle_indexes) / remaining)
            for offset in range(remaining):
                selected_indexes.add(middle_indexes[min(int(offset * step), len(middle_indexes) - 1)])

    return [chunks[index] for index in sorted(selected_indexes)[:max_chunks]]

# Use: normalise agent JSON fields into clean string lists.
# Args: value may be a list, a single string, or an empty/unsupported value.
def normalize_list(value):
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []

# Use: remove duplicate strings while preserving first-seen order.
# Args: items is any iterable; limit optionally caps how many unique values are returned.
def unique_items(items, limit=None):
    seen = []
    for item in items:
        clean = re.sub(r"\s+", " ", str(item)).strip()
        if clean and clean.lower() not in [existing.lower() for existing in seen]:
            seen.append(clean)

        if limit and len(seen) >= limit:
            break

    return seen

NCBI_RATE_LIMITER = RateLimiter(NCBI_MAX_REQUESTS_PER_SECOND)
