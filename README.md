# Medical Case Report Mining Agent (MCRMA)

```text
 __  __  ____ ____  __  __    _
|  \/  |/ ___|  _ \|  \/  |  / \
| |\/| | |   | |_) | |\/| | / _ \
| |  | | |___|  _ <| |  | |/ ___ \
|_|  |_|\____|_| \_\_|  |_/_/   \_\

Medical Case Report Mining Agent
MCRMA | PubMed discovery -> full-text review -> verified case reports
```

Medical Case Report Mining Agent (MCRMA) is a command-line literature mining tool for finding PubMed case-report pages, retrieving accessible full text, and using a local LLM agent to decide whether the article contains patient-specific clinical information useful for dataset creation.

The pipeline:

1. Searches Google for PubMed pages matching a disease and `"case report"`.
2. Deduplicates results by PMID.
3. Retrieves PubMed metadata through NCBI E-utilities.
4. Looks for accessible full text through PubMed Central, DOI/publisher links, HTML pages, and PDF links.
5. Extracts article text from PMC XML, HTML, PDF files, or existing local `.txt`/`.pdf` files.
6. Reviews extracted text with a local LLM agent.
7. Saves accepted case-report files and writes a JSON file containing every reviewed record.

Articles are rejected when full text cannot be retrieved, accessible text is too short for review, access appears blocked by login/paywall/captcha pages, PDF text cannot be extracted, or the Ollama review does not find enough doctor-useful patient case information.

This project is for literature mining and dataset preparation. It is not a medical diagnosis or treatment tool.

## Features

* Google-powered discovery of PubMed case-report pages
* PubMed metadata retrieval through NCBI E-utilities
* PubMed Central XML full-text retrieval when available
* Publisher/DOI/PMC full-text and PDF discovery
* PDF and HTML text extraction
* Local LLM Agent-based review of extracted full text
* Chunked review for long articles
* Automatic rejection of inaccessible, too-short, or unsuitable records
* Saving of accepted report files
* Structured JSON output for accepted and rejected records
* Direct review of existing local PDF or TXT files without a new search

## Project Layout

* `main.py`: command-line entry point and runtime configuration.
* `search.py`: Google search and PubMed-link collection.
* `pubmed.py`: PubMed and PubMed Central metadata helpers.
* `retrieval.py`: full-text retrieval from PMC XML, publisher pages, PDFs, and existing local files.
* `review_agent.py`: LLM agent review, final decisions, output JSON, and accepted-file saving.
* `utils.py`: shared settings, prompts, file helpers, Ollama options, and text/PDF utilities.
* `requirements.txt`: Python package dependencies.

## Installation

Clone the repository:

```bash
git clone https://github.com/me-unpredictable/MCRMA.git
cd MCRMA
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Install the Playwright Chromium browser:

```bash
playwright install chromium
```

Install Ollama from:

```text
https://ollama.com
```

Verify Ollama is available:

```bash
ollama --version
```

Pull the default LLM agent model:

```bash
ollama pull llama3.2:1b
```

Other locally installed Ollama models can also be selected as the LLM agent.

## Running

Start Ollama, then run:

```bash
python main.py
```

If required command-line arguments are not supplied, the program asks for them interactively. Typical prompts include:

* disease name
* output directory
* maximum Google results
* maximum Google result pages
* LLM agent

Example command:

```bash
python main.py \
  --disease "Tuberculosis" \
  --model llama3.2:1b \
  --save-dir dataset/tuberculosis \
  --max-results 300 \
  --max-pages 30
```

By default, Google search runs in a visible browser window so human verification can be completed if Google asks for it. Use `--google-headless` to run that browser headlessly.

## Review Existing Files

To skip Google/PubMed retrieval and review local files directly:

```bash
python main.py --review-existing-path ./downloaded_reports
```

The path may be a single `.pdf` or `.txt` file, or a directory containing `.pdf` and `.txt` files. Directories are scanned recursively.

When `--save-dir` is omitted in this mode, the reviewed JSON and accepted file copies are written to the reviewed path. If `--review-existing-path` points to a single file, provide `--save-dir` explicitly.

## Command-Line Arguments

| Argument | Description |
| --- | --- |
| `--disease` | Disease name used to build the Google query. |
| `--model` | Local Ollama model used as the LLM agent. Use `0` for the default agent. |
| `--save-dir` | Output directory for accepted files and the final JSON. |
| `--review-existing-path` | Review existing `.pdf`/`.txt` files instead of searching. |
| `--max-results` | Maximum unique Google result links to keep. |
| `--max-pages` | Maximum Google result pages to scan. |
| `--google-headless` | Run Google search without a visible browser window. |
| `--google-profile-dir` | Persistent browser profile directory for Google cookies. |
| `--ollama-url` | Ollama `/api/generate` endpoint. |
| `--user-agent` | HTTP User-Agent for PubMed and full-text requests. |
| `--final-json-name` | Filename for the final reviewed-records JSON. |
| `--min-full-text-chars` | Minimum extracted characters required before agent review. |
| `--chunk-chars` | Characters per review chunk. |
| `--chunk-overlap-chars` | Character overlap between review chunks. |
| `--max-helpful-chunks` | Maximum helpful chunk reviews stored in output JSON. |
| `--keep-alive` | Ollama `keep_alive` value. |
| `--gpu-profile-mb` | Override the automatic Ollama GPU memory budget. |
| `--num-ctx` | Override Ollama `num_ctx`. |
| `--num-batch` | Override Ollama `num_batch`. |
| `--num-gpu` | Override Ollama `num_gpu`; `-1` lets Ollama offload as much as it can. |
| `--num-predict` | Override Ollama `num_predict`. |
| `--temperature` | Override Ollama temperature. |
| `--ollama-read-timeout` | Timeout, in seconds, for one Ollama chunk response. |
| `--max-agent-chunks` | Maximum chunks sent to the agent per article. |
| `--max-agent-timeouts` | Maximum timed-out chunks before skipping the article. |

## Search Workflow

```text
Google Search
        |
Collect Candidate Links
        |
Keep PubMed PMIDs
        |
Fetch PubMed Metadata
        |
Find PMC / DOI / Publisher Links
        |
Retrieve PMC XML, HTML, or PDF Text
        |
Chunk Full Text
        |
LLM Agent Review
        |
Accept or Reject
        |
Save Accepted Files and Final JSON
```

## Output

Example output directory:

```text
dataset/
└── tuberculosis/
    ├── full_text_reviewed_records.json
    ├── 30294837_Example_Case_Report_Title.pdf
    ├── 40182763_Another_Case_Report_Title.txt
    └── ...
```

Accepted reports are copied or written into the selected output directory as `.pdf` or `.txt` files. Rejected reports are not saved as report files.

`full_text_reviewed_records.json` contains all reviewed records, including accepted, rejected, and error records. Large extracted full-text fields and temporary file paths are removed before writing the final JSON.

Common JSON fields include:

* PubMed metadata such as PMID, URL, title, journal, DOI, PMCID, abstract, and publication types
* retrieval status and full-text source information
* final status
* agent decision, reason, confidence, and accepted/rejected flags
* article type and proper-case-report decision
* extracted patient history
* symptoms or presentation
* physical parameters
* blood reports
* imaging findings
* treatment or outcome
* final diagnosis
* missing-data and rejection details

## Notes

* PubMed and PMC requests are rate-limited in code.
* Search and publisher-page retrieval depend on external websites and can fail because of network issues, changed page layouts, access restrictions, or Google verification.
* Ollama must be installed and running locally before review requests can succeed.
* PDF text extraction depends on extractable text being present in the PDF; scanned image-only PDFs may be rejected unless text can be extracted.
