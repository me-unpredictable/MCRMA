"""Command-line entry point for the medical case report mining pipeline.

Author: Vishal Patel (me_Unpredictable)
Use: main.py orchestrates Google discovery, PubMed metadata fetch, full-text retrieval, and Ollama review.
"""

import argparse
import time
from pathlib import Path

import pubmed
import retrieval
import review_agent
import search
import utils
from pubmed import fetch_pubmed_records
from retrieval import load_existing_full_text_records, retrieve_full_text_records
from review_agent import review_prepared_full_text_records
from search import (
    build_google_query,
    count_links_in_search_entries,
    google_search,
    load_search_results,
    save_search_results,
)
from utils import (
    DEFAULT_MODEL,
    ask_disease_name,
    ask_int,
    print_boot_banner,
    resolve_agent_model,
    resolve_save_dir,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Search Google/PubMed for disease case reports, deduplicate links, and verify full text with Ollama."
    )
    parser.add_argument("--disease", help="Disease name to search for.")
    parser.add_argument(
        "--model",
        help=f"Ollama model to use for verification. Use 0 for default {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--save-dir",
        help="Directory where accepted PDFs/text files and final JSON will be saved.",
    )
    parser.add_argument(
        "--review-existing-path",
        help="Skip search/retrieval and run agent review directly on existing .txt/.pdf files from this file or directory.",
    )
    parser.add_argument("--max-results", type=int, help="Maximum unique Google result links to keep.")
    parser.add_argument("--max-pages", type=int, help="Maximum Google result pages to scan.")
    parser.add_argument(
        "--google-headless",
        action="store_true",
        help="Run the Google search browser headlessly. Visible browser is the default for human verification.",
    )
    parser.add_argument(
        "--google-profile-dir",
        help=f"Persistent browser profile directory for Google search cookies. Default: {utils.GOOGLE_PROFILE_DIR}",
    )
    parser.add_argument("--ollama-url", help=f"Ollama generate endpoint. Default: {utils.OLLAMA_URL}")
    parser.add_argument("--user-agent", help=f"HTTP user agent for PubMed/full-text requests. Default: {utils.HEADERS['User-Agent']}")
    parser.add_argument("--search-results-json", help=f"Path for appended raw Google search results. Default: {utils.SEARCH_RESULTS_JSON}")
    parser.add_argument(
        "--verify-all-saved-search-results",
        action="store_true",
        help="Verify every entry currently saved in search-results-json instead of only this run's links.",
    )
    parser.add_argument("--clean-records-json", help=f"Path for fetched/deduplicated PubMed metadata. Default: {utils.CLEAN_RECORDS_JSON}")
    parser.add_argument("--final-json-name", help=f"Filename for final reviewed records inside save-dir. Default: {utils.FINAL_JSON_NAME}")
    parser.add_argument("--min-full-text-chars", type=int, help=f"Minimum extracted characters required before full-text review. Default: {utils.MIN_FULL_TEXT_CHARS}")
    parser.add_argument("--chunk-chars", type=int, help=f"Characters per LLM review chunk. Default: {utils.CHUNK_CHARS}")
    parser.add_argument("--chunk-overlap-chars", type=int, help=f"Overlap between LLM review chunks. Default: {utils.CHUNK_OVERLAP_CHARS}")
    parser.add_argument("--max-helpful-chunks", type=int, help=f"Maximum helpful chunk reviews stored in output. Default: {utils.MAX_HELPFUL_CHUNKS_IN_OUTPUT}")
    parser.add_argument("--keep-alive", help=f"Ollama keep_alive value. Default: {utils.OLLAMA_KEEP_ALIVE}")
    parser.add_argument("--gpu-profile-mb", type=int, help="Force the Ollama GPU memory budget in MB instead of using 80%% of detected GPU memory.")
    parser.add_argument("--num-ctx", type=int, help="Override Ollama num_ctx.")
    parser.add_argument("--num-batch", type=int, help="Override Ollama num_batch.")
    parser.add_argument("--num-gpu", type=int, help="Override Ollama num_gpu. -1 lets Ollama offload as much as possible.")
    parser.add_argument("--num-predict", type=int, help=f"Override Ollama num_predict. Default: {utils.OLLAMA_NUM_PREDICT}")
    parser.add_argument("--temperature", type=float, help="Override Ollama temperature. Default: 0")
    parser.add_argument("--ollama-read-timeout", type=int, help=f"Seconds to wait for one Ollama chunk response. Default: {utils.OLLAMA_READ_TIMEOUT}")
    parser.add_argument("--max-agent-chunks", type=int, help=f"Maximum chunks sent to the agent per article. Default: {utils.MAX_AGENT_CHUNKS}")
    parser.add_argument("--max-agent-timeouts", type=int, help=f"Maximum timed-out chunks before skipping the article. Default: {utils.MAX_AGENT_TIMEOUTS_PER_ARTICLE}")
    return parser.parse_args()


def _set_many(name, value, modules):
    if value is None:
        return
    for module in modules:
        if hasattr(module, name):
            setattr(module, name, value)


def configure_runtime(args):
    _set_many("OLLAMA_URL", args.ollama_url, [utils, review_agent])
    if args.user_agent is not None:
        utils.HEADERS["User-Agent"] = args.user_agent
    _set_many("SEARCH_RESULTS_JSON", args.search_results_json, [utils, search])
    _set_many("CLEAN_RECORDS_JSON", args.clean_records_json, [utils, pubmed, retrieval])
    _set_many("FINAL_JSON_NAME", args.final_json_name, [utils, review_agent])
    _set_many("MIN_FULL_TEXT_CHARS", args.min_full_text_chars, [utils, retrieval, review_agent])
    _set_many("CHUNK_CHARS", args.chunk_chars, [utils])
    _set_many("CHUNK_OVERLAP_CHARS", args.chunk_overlap_chars, [utils])
    _set_many("MAX_HELPFUL_CHUNKS_IN_OUTPUT", args.max_helpful_chunks, [utils, review_agent])
    _set_many("OLLAMA_KEEP_ALIVE", args.keep_alive, [utils, review_agent])
    _set_many("OLLAMA_READ_TIMEOUT", args.ollama_read_timeout, [utils, review_agent])
    _set_many("MAX_AGENT_CHUNKS", args.max_agent_chunks, [utils, review_agent])
    _set_many("MAX_AGENT_TIMEOUTS_PER_ARTICLE", args.max_agent_timeouts, [utils, review_agent])


def main():
    args = parse_args()
    configure_runtime(args)
    print_boot_banner()

    if args.review_existing_path:
        model_name = resolve_agent_model(args.model)
        default_save_dir = str(Path(args.review_existing_path).resolve())
        save_dir = resolve_save_dir("existing_case_reports", args.save_dir or default_save_dir)
        prepared_records = load_existing_full_text_records(args.review_existing_path)
        review_prepared_full_text_records(
            prepared_records,
            save_dir,
            model_name,
            gpu_profile_mb=args.gpu_profile_mb,
            num_ctx=args.num_ctx,
            num_batch=args.num_batch,
            num_gpu=args.num_gpu,
            num_predict=args.num_predict,
            temperature=args.temperature if args.temperature is not None else 0,
        )
        return

    disease = args.disease.strip() if args.disease and args.disease.strip() else ask_disease_name()
    model_name = resolve_agent_model(args.model)
    save_dir = resolve_save_dir(disease, args.save_dir)
    max_results = args.max_results if args.max_results is not None else ask_int("Maximum Google results to collect", 200)
    max_pages = args.max_pages if args.max_pages is not None else ask_int("Maximum Google pages to scan", 20)

    query = build_google_query(disease)
    print(f"\nGoogle query:\n{query}")

    links = google_search(
        query,
        max_results=max_results,
        max_pages=max_pages,
        headless=args.google_headless,
        profile_dir=args.google_profile_dir or utils.GOOGLE_PROFILE_DIR,
    )
    search_entries = [
        {
            "query": query,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "links": links,
        }
    ]
    save_search_results(query, links)

    saved_search_entries = load_search_results()
    print("\nVerification input summary:")
    print(f"Current run links: {count_links_in_search_entries(search_entries)}")
    print(f"Total links saved in {search.SEARCH_RESULTS_JSON}: {count_links_in_search_entries(saved_search_entries)}")

    if args.verify_all_saved_search_results:
        search_entries_for_verification = saved_search_entries
        print("Verification mode: all saved search-result entries")
    else:
        search_entries_for_verification = search_entries
        print("Verification mode: current run only")

    records = fetch_pubmed_records(search_entries_for_verification)
    prepared_records = retrieve_full_text_records(records, save_dir)
    review_prepared_full_text_records(
        prepared_records,
        save_dir,
        model_name,
        gpu_profile_mb=args.gpu_profile_mb,
        num_ctx=args.num_ctx,
        num_batch=args.num_batch,
        num_gpu=args.num_gpu,
        num_predict=args.num_predict,
        temperature=args.temperature if args.temperature is not None else 0,
    )


if __name__ == "__main__":
    main()
