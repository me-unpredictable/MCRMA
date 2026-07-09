# Medical Case Report Mining Agent

Author: Vishal Patel (me_Unpredictable)

This project searches PubMed-linked Google results for disease case reports, fetches PubMed metadata, retrieves accessible full text, and uses a local Ollama model to decide whether each article contains doctor-useful patient case information.

## Project Layout

- `main.py`: command-line entry point for the full pipeline.
- `case_report_pipeline.py`: backward-compatible launcher that calls `main.py`.
- `search.py`: Google search and raw link collection.
- `pubmed.py`: PubMed/PubMed Central metadata and API helpers.
- `retrieval.py`: full-text retrieval from PMC XML, PDFs, and HTML pages.
- `review_agent.py`: Ollama-based case-report review and output saving.
- `utils.py`: shared settings, prompts, file helpers, model helpers, and text/PDF utilities.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
```

Install Ollama separately and make sure the model you want is available locally:

```bash
ollama pull llama3.2:1b
```

## Usage

Run the full pipeline:

```bash
python main.py --disease tuberculosis --model 0 --max-results 50 --max-pages 5
```

Review existing downloaded `.txt` or `.pdf` files without running search/retrieval:

```bash
python main.py --review-existing-path dataset/tuberculosis --model 0
```

The legacy command still works:

```bash
python case_report_pipeline.py --help
```

## Outputs

By default the pipeline writes:

- `search_results.json`: raw Google search links.
- `clean_pubmed_records.json`: deduplicated PubMed metadata and retrieval progress.
- `dataset/<disease>/full_text_reviewed_records.json`: final reviewed records.
- accepted `.pdf` or `.txt` case reports in `dataset/<disease>/`.

## Notes

Use this for literature mining and dataset preparation support, not clinical decision-making. Respect publisher terms of service and access restrictions when retrieving full text.
