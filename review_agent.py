"""Ollama review agent utilities that verify doctor-useful case-report content

Author: Vishal Patel (me_Unpredictable)
Use: review_agent.py contains the ollama review agent utilities that verify doctor-useful case-report content for the medical case report mining pipeline.
"""

import json
import contextlib
import shutil
from pathlib import Path

import requests

from utils import (
    FINAL_JSON_NAME,
    MAX_AGENT_CHUNKS,
    MAX_AGENT_TIMEOUTS_PER_ARTICLE,
    MAX_HELPFUL_CHUNKS_IN_OUTPUT,
    MIN_FULL_TEXT_CHARS,
    OLLAMA_CONNECT_TIMEOUT,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_READ_TIMEOUT,
    OLLAMA_URL,
    build_ollama_options,
    chunk_text,
    clean_filename,
    normalize_list,
    print_ollama_performance_profile,
    select_agent_chunks,
    unique_items,
)


# Use: ask Ollama to review one text chunk for doctor-useful case-report evidence.
# Args: record supplies title/context; chunk is article text; chunk_number/total_chunks aid the prompt; model_name and ollama_options configure Ollama.
def ask_ollama_chunk(record, chunk, chunk_number, total_chunks, model_name, ollama_options):
    prompt = f"""
You are reviewing ONE SMALL CHUNK from a medical article.

Your job is only to find patient-specific clinical information useful to another doctor.
The final diagnosis is optional context. Do not reject just because this single chunk is incomplete.
Mark has_helpful_patient_data true if this chunk contains useful patient history, symptoms, blood/lab reports, vitals, physical exam findings, X-ray/imaging findings, observations, or treatment response.

Return ONLY valid JSON:
{{
  "has_helpful_patient_data": true or false,
  "article_type_hint": "case report", "case series", "review", "abstract only", "unknown", or "other",
  "is_proper_case_report_hint": true or false,
  "patient_history": ["age, sex, risk factors, exposure, comorbidities, past history, medication history, or empty list"],
  "symptoms_or_presentation": ["symptoms, complaints, presentation details, observations, or empty list"],
  "physical_parameters": ["vitals, physical examination findings, weight, oxygen saturation, blood pressure, pulse, respiratory rate, temperature, or empty list"],
  "blood_reports": ["blood tests, lab values, CBC, CRP, ESR, liver/kidney tests, serology, culture, PCR, or empty list"],
  "imaging_findings": ["X-ray, CT, MRI, ultrasound, pathology, biopsy, or other imaging/visual findings, or empty list"],
  "treatment_or_outcome": ["treatment response, clinical course, outcome, or empty list"],
  "final_diagnosis": ["diagnosis names found in this chunk if present, or empty list"],
  "reason": "short reason"
}}

TITLE:
{record.get("title", "")}

CHUNK {chunk_number} OF {total_chunks}:
{chunk}
"""

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": ollama_options,
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=(OLLAMA_CONNECT_TIMEOUT, OLLAMA_READ_TIMEOUT),
        )
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        return {
            "has_helpful_patient_data": False,
            "article_type_hint": "unknown",
            "is_proper_case_report_hint": False,
            "patient_history": [],
            "symptoms_or_presentation": [],
            "physical_parameters": [],
            "blood_reports": [],
            "imaging_findings": [],
            "treatment_or_outcome": [],
            "final_diagnosis": [],
            "reason": f"Ollama timeout on chunk {chunk_number}/{total_chunks}",
            "agent_error_type": "timeout",
            "raw_error": str(exc),
        }
    except requests.exceptions.RequestException as exc:
        return {
            "has_helpful_patient_data": False,
            "article_type_hint": "unknown",
            "is_proper_case_report_hint": False,
            "patient_history": [],
            "symptoms_or_presentation": [],
            "physical_parameters": [],
            "blood_reports": [],
            "imaging_findings": [],
            "treatment_or_outcome": [],
            "final_diagnosis": [],
            "reason": f"Ollama request failed on chunk {chunk_number}/{total_chunks}",
            "agent_error_type": "request_error",
            "raw_error": str(exc),
        }

    try:
        raw = response.json().get("response", "{}")
    except Exception as exc:
        return {
            "has_helpful_patient_data": False,
            "article_type_hint": "unknown",
            "is_proper_case_report_hint": False,
            "patient_history": [],
            "symptoms_or_presentation": [],
            "physical_parameters": [],
            "blood_reports": [],
            "imaging_findings": [],
            "treatment_or_outcome": [],
            "final_diagnosis": [],
            "reason": "Invalid HTTP JSON response from Ollama",
            "agent_error_type": "response_error",
            "raw_error": str(exc),
        }

    try:
        review = json.loads(raw)
    except Exception:
        return {
            "has_helpful_patient_data": False,
            "article_type_hint": "unknown",
            "is_proper_case_report_hint": False,
            "patient_history": [],
            "symptoms_or_presentation": [],
            "physical_parameters": [],
            "blood_reports": [],
            "imaging_findings": [],
            "treatment_or_outcome": [],
            "final_diagnosis": [],
            "reason": "Invalid JSON from Ollama",
            "agent_error_type": "invalid_json",
            "raw_response": raw,
        }

    return {
        "has_helpful_patient_data": bool(review.get("has_helpful_patient_data")),
        "article_type_hint": review.get("article_type_hint", "unknown"),
        "is_proper_case_report_hint": bool(review.get("is_proper_case_report_hint")),
        "patient_history": normalize_list(review.get("patient_history", [])),
        "symptoms_or_presentation": normalize_list(review.get("symptoms_or_presentation", [])),
        "physical_parameters": normalize_list(review.get("physical_parameters", [])),
        "blood_reports": normalize_list(review.get("blood_reports", [])),
        "imaging_findings": normalize_list(review.get("imaging_findings", [])),
        "treatment_or_outcome": normalize_list(review.get("treatment_or_outcome", [])),
        "final_diagnosis": normalize_list(review.get("final_diagnosis", [])),
        "reason": review.get("reason", ""),
    }

# Use: combine chunk-level agent reviews into one article-level decision.
# Args: record is the article metadata; chunk_reviews are parsed JSON reviews; total_chunks is the selected chunk count.
def build_chunked_review(record, chunk_reviews, total_chunks):
    helpful_reviews = [
        review for review in chunk_reviews
        if review.get("has_helpful_patient_data")
        or review.get("patient_history")
        or review.get("symptoms_or_presentation")
        or review.get("physical_parameters")
        or review.get("blood_reports")
        or review.get("imaging_findings")
        or review.get("treatment_or_outcome")
        or review.get("final_diagnosis")
    ]

    article_type_hints = [
        review.get("article_type_hint")
        for review in helpful_reviews
        if review.get("article_type_hint") and review.get("article_type_hint") != "unknown"
    ]
    if "case report" in article_type_hints:
        article_type = "case report"
    elif "case series" in article_type_hints:
        article_type = "case series"
    else:
        article_type = article_type_hints[0] if article_type_hints else "unknown"

    patient_history = unique_items(
        item for review in helpful_reviews for item in normalize_list(review.get("patient_history"))
    )
    symptoms = unique_items(
        item for review in helpful_reviews for item in normalize_list(review.get("symptoms_or_presentation"))
    )
    physical_parameters = unique_items(
        item for review in helpful_reviews for item in normalize_list(review.get("physical_parameters"))
    )
    blood_reports = unique_items(
        item for review in helpful_reviews for item in normalize_list(review.get("blood_reports"))
    )
    imaging_findings = unique_items(
        item for review in helpful_reviews for item in normalize_list(review.get("imaging_findings"))
    )
    treatment_or_outcome = unique_items(
        item for review in helpful_reviews for item in normalize_list(review.get("treatment_or_outcome"))
    )
    diagnoses = unique_items(
        item for review in helpful_reviews for item in normalize_list(review.get("final_diagnosis"))
    )

    clinical_evidence = (
        physical_parameters
        + blood_reports
        + imaging_findings
        + treatment_or_outcome
    )
    has_patient_case = bool(patient_history or symptoms or clinical_evidence)
    has_symptoms = bool(symptoms)
    has_diagnosis = bool(diagnoses)
    has_blood_reports = bool(blood_reports)
    has_imaging_findings = bool(imaging_findings)
    has_physical_parameters = bool(physical_parameters)
    has_clinical_evidence = bool(clinical_evidence)
    has_doctor_useful_patient_data = bool(patient_history or symptoms or clinical_evidence)
    inferred_case_report = has_patient_case and has_doctor_useful_patient_data
    is_proper_case_report = (
        article_type in {"case report", "case series"}
        or any(review.get("is_proper_case_report_hint") for review in helpful_reviews)
        or inferred_case_report
    )

    missing_data = []
    if not has_patient_case:
        missing_data.append("patient_case_or_medical_history")
    if not has_doctor_useful_patient_data:
        missing_data.append("doctor_useful_patient_history_or_clinical_parameters")
    if not is_proper_case_report:
        missing_data.append("proper_case_report_confirmation")

    decision = "accept" if not missing_data else "reject"
    confidence = 0.85 if decision == "accept" else 0.35
    helpful_chunk_count = len(helpful_reviews)

    if decision == "accept":
        reason = (
            "Accepted from chunked review: helpful patient medical history or clinical "
            "parameters were found across smaller chunks."
        )
        rejected_by = None
    else:
        reason = (
            "Rejected by agent: chunked review did not find enough doctor-useful "
            "case report data across the article chunks."
        )
        rejected_by = "agent"

    review = {
        "decision": decision,
        "confidence": confidence,
        "reason": reason,
        "missing_data": missing_data,
        "article_type": article_type,
        "is_proper_case_report": is_proper_case_report,
        "final_diagnosis": "; ".join(diagnoses),
        "patient_history": patient_history,
        "symptoms_or_presentation": symptoms,
        "physical_parameters": physical_parameters,
        "blood_reports": blood_reports,
        "imaging_findings": imaging_findings,
        "treatment_or_outcome": treatment_or_outcome,
        "clinical_evidence": clinical_evidence,
        "has_patient_case": has_patient_case,
        "has_symptoms": has_symptoms,
        "has_diagnosis": has_diagnosis,
        "has_blood_reports": has_blood_reports,
        "has_imaging_findings": has_imaging_findings,
        "has_physical_parameters": has_physical_parameters,
        "has_clinical_evidence": has_clinical_evidence,
        "suitable_for_dataset": decision == "accept",
        "chunks_reviewed": total_chunks,
        "helpful_chunks": helpful_chunk_count,
        "helpful_chunk_reviews": helpful_reviews[:MAX_HELPFUL_CHUNKS_IN_OUTPUT],
    }

    if rejected_by:
        review["rejected_by"] = rejected_by

    return review

# Use: create a standard rejection review when full text is missing or unusable.
# Args: reason is user-readable; missing_data lists the fields that prevented review.
def missing_text_review(reason, missing_data):
    return {
        "decision": "reject",
        "reason": reason,
        "rejected_by": "full_text_fetcher",
        "missing_data": missing_data,
        "article_type": "unknown",
        "is_proper_case_report": False,
        "final_diagnosis": "",
        "patient_history": [],
        "symptoms_or_presentation": [],
        "physical_parameters": [],
        "blood_reports": [],
        "imaging_findings": [],
        "treatment_or_outcome": [],
        "clinical_evidence": [],
        "has_patient_case": False,
        "has_symptoms": False,
        "has_diagnosis": False,
        "has_blood_reports": False,
        "has_imaging_findings": False,
        "has_physical_parameters": False,
        "has_clinical_evidence": False,
        "suitable_for_dataset": False,
    }

# Use: split full text into selected chunks and review them with Ollama.
# Args: record is updated with chunk counts; full_text is article text; model_name and ollama_options configure Ollama.
def ask_ollama_full_text(record, full_text, model_name, ollama_options):
    all_chunks = chunk_text(full_text)
    if not all_chunks:
        review = missing_text_review(
            "No full text chunks could be created for agent review",
            ["full_text_chunks"],
        )
        review["chunks_reviewed"] = 0
        return review

    chunks = select_agent_chunks(all_chunks)
    record["agent_chunks_available"] = len(all_chunks)
    record["agent_chunks_selected"] = len(chunks)

    chunk_reviews = []
    total_chunks = len(chunks)
    for index, chunk in enumerate(chunks, start=1):
        chunk_review = ask_ollama_chunk(
            record,
            chunk,
            index,
            total_chunks,
            model_name,
            ollama_options,
        )
        chunk_reviews.append(chunk_review)

        timeout_count = sum(
            1 for review in chunk_reviews
            if review.get("agent_error_type") == "timeout"
        )
        if timeout_count >= MAX_AGENT_TIMEOUTS_PER_ARTICLE:
            break

    review = build_chunked_review(record, chunk_reviews, total_chunks)
    review["chunks_available"] = len(all_chunks)
    review["chunks_selected"] = len(chunks)
    review["chunks_reviewed"] = len(chunk_reviews)
    review["agent_timeout_chunks"] = sum(
        1 for chunk_review in chunk_reviews
        if chunk_review.get("agent_error_type") == "timeout"
    )
    review["agent_request_error_chunks"] = sum(
        1 for chunk_review in chunk_reviews
        if chunk_review.get("agent_error_type") == "request_error"
    )
    review["agent_error_chunks"] = sum(
        1 for chunk_review in chunk_reviews
        if chunk_review.get("agent_error_type")
    )
    return review

# Use: turn a final status and review reason into a concise console message.
# Args: record is a reviewed article dictionary with final_status and optional full_text_review.
def format_final_status(record):
    status = record.get("final_status", "unknown")
    review = record.get("full_text_review") or {}
    review_reason = review.get("reason") or ""
    last_error = record.get("last_full_text_error") or record.get("full_text_error") or ""
    reason = review_reason or last_error
    status_context = " ".join([status, review_reason, last_error]).lower()
    rejected_by = review.get("rejected_by")
    saved_file = record.get("saved_file")

    if status.startswith("accepted"):
        if status == "accepted_pdf_downloaded":
            detail = "accepted: verified case report, PDF downloaded"
        elif status == "accepted_pubmed_api_full_text_saved_as_txt":
            detail = "accepted: verified case report from PubMed/PMC API, saved as text"
        elif status == "accepted_html_saved_as_pdf":
            detail = "accepted: verified case report, HTML saved as PDF"
        elif status == "accepted_html_saved_as_txt":
            detail = "accepted: verified case report, saved as text because PDF export was unavailable"
        else:
            detail = f"accepted: {status.replace('_', ' ')}"

        if saved_file:
            detail += f" -> {saved_file}"
        return detail

    if rejected_by == "agent":
        detail = "rejected: agent rejected document as not a useful case report"
    elif "paywall" in status_context or "login" in status_context or "captcha" in status_context:
        detail = "rejected: non-free/login/captcha access blocked full text"
    elif "no full-text links" in status_context:
        detail = "rejected: no full-text links available on PubMed"
    elif "no accessible full text" in status_context:
        detail = "rejected: no accessible full text or usable PDF found"
    elif "missing extractable full text" in status_context:
        detail = "rejected: PDF found but text could not be extracted"
    elif "insufficient_full_text" in status_context or "missing_or_insufficient_full_text" in status_context:
        detail = "rejected: page had no usable article text"
    elif status == "error":
        detail = "error: processing failed"
    else:
        detail = f"rejected: {status.replace('_', ' ')}"

    if reason:
        detail += f" ({reason})"
    return detail

# Use: map an accepted prepared source type to the final status string.
# Args: record supplies prepared_full_text_source_type; review supplies the accept/reject decision.
def final_status_for_prepared_source(record, review):
    if review.get("decision") != "accept":
        return "rejected_after_full_text_review"

    source_type = record.get("prepared_full_text_source_type", "")
    if source_type == "pubmed_pmc_api":
        return "accepted_pubmed_api_full_text_saved_as_txt"
    if source_type in {"pdf_download", "pdf_link_on_page", "existing_pdf"}:
        return "accepted_pdf_downloaded"
    if source_type in {"html_full_text", "existing_text"}:
        return "accepted_html_saved_as_txt"
    return "accepted_prepared_full_text"

# Use: add flat agent summary fields for easier filtering in final JSON.
# Args: record is updated in place after full_text_review has been attached.
def attach_review_summary(record):
    review = record.get("full_text_review") or {}
    decision = review.get("decision", "error" if record.get("final_status") == "error" else "unknown")
    record["agent_decision"] = decision
    record["agent_reason"] = review.get("reason") or record.get("full_text_error") or ""
    record["agent_confidence"] = review.get("confidence")
    record["agent_accepted"] = decision == "accept"
    record["agent_rejected"] = decision == "reject"
    return record

# Use: choose a non-conflicting output file path.
# Args: path is the desired output path; _2, _3, etc. are added when needed.
def unique_output_path(path):
    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    counter = 2

    while True:
        candidate = parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1

# Use: save an accepted case report into the selected output directory.
# Args: record supplies text or a temporary source PDF; save_dir is the final accepted-files directory.
def save_accepted_case_report_file(record, save_dir):
    pmid = record.get("pmid", "unknown")
    title = clean_filename(record.get("title", "")) or "case_report"
    source_file = record.get("prepared_full_text_file", "")
    output_dir = save_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if source_file and Path(source_file).exists() and Path(source_file).suffix.lower() == ".pdf":
        output_path = unique_output_path(output_dir / f"{pmid}_{title}.pdf")
        if Path(source_file).resolve() != output_path.resolve():
            shutil.copy2(source_file, output_path)
    else:
        output_path = unique_output_path(output_dir / f"{pmid}_{title}.txt")
        output_path.write_text(record.get("prepared_full_text", ""), encoding="utf-8")

    record["final_case_report_file"] = str(output_path)
    record["saved_file"] = str(output_path)
    return output_path

# Use: delete a temporary fetched file after review.
# Args: record may contain prepared_full_text_file and temporary_fetched_file; accepted copies are preserved.
def cleanup_temporary_fetched_file(record):
    if not record.get("temporary_fetched_file"):
        return

    file_path = record.get("prepared_full_text_file")
    if not file_path:
        return

    path = Path(file_path)
    saved_file = record.get("saved_file")
    if saved_file and path.exists() and path.resolve() == Path(saved_file).resolve():
        return

    with contextlib.suppress(FileNotFoundError):
        path.unlink()

# Use: remove bulky or temporary fields before writing final JSON.
# Args: record is the reviewed article; returns a shallow cleaned copy.
def final_json_record(record):
    clean = dict(record)
    clean.pop("prepared_full_text", None)
    clean.pop("prepared_full_text_file", None)
    clean.pop("temporary_fetched_file", None)
    return clean

# Use: review one prepared full-text record and save it if accepted.
# Args: record contains prepared_full_text; model_name and ollama_options configure Ollama; save_dir receives accepted files.
def review_prepared_full_text_record(record, model_name, ollama_options, save_dir):
    full_text = record.get("prepared_full_text", "")

    if not full_text:
        record["final_status"] = "rejected"
        record["full_text_review"] = missing_text_review(
            "No prepared full text available; agent review did not fetch anything",
            ["prepared_full_text"],
        )
        return attach_review_summary(record)

    if len(full_text) < MIN_FULL_TEXT_CHARS:
        record["final_status"] = "rejected"
        record["full_text_review"] = missing_text_review(
            "Prepared full text is too short for agent review",
            ["prepared_full_text_minimum_length"],
        )
        return attach_review_summary(record)

    review = ask_ollama_full_text(record, full_text, model_name, ollama_options)
    record["full_text_review"] = review
    record["full_text_source"] = record.get("prepared_full_text_source")

    record["final_status"] = final_status_for_prepared_source(record, review)
    if review.get("decision") == "accept":
        save_accepted_case_report_file(record, save_dir)

    return attach_review_summary(record)

# Use: review all prepared records and write the single final JSON output.
# Args: records are in-memory prepared articles; save_dir receives JSON/files; GPU and chunk settings override Ollama defaults when provided.
def review_prepared_full_text_records(
    records,
    save_dir,
    model_name,
    gpu_profile_mb=None,
    num_ctx=None,
    num_batch=None,
    num_gpu=None,
    num_predict=None,
    temperature=0,
):
    output_json = save_dir / FINAL_JSON_NAME
    reviewed = []
    ollama_profile = build_ollama_options(
        gpu_profile_mb=gpu_profile_mb,
        num_ctx=num_ctx,
        num_batch=num_batch,
        num_gpu=num_gpu,
        num_predict=num_predict,
        temperature=temperature,
    )
    ollama_options = ollama_profile["options"]
    ready_count = sum(
        1 for record in records
        if len(record.get("prepared_full_text", "")) >= MIN_FULL_TEXT_CHARS
    )
    empty_count = sum(
        1 for record in records
        if not record.get("prepared_full_text", "")
    )
    too_short_count = len(records) - ready_count - empty_count

    print("\nReviewing prepared full text")
    print(f"Loaded {len(records)} prepared records.")
    print(f"Agent-ready records: {ready_count} | too short: {too_short_count} | empty: {empty_count}")
    print(f"Accepted reports directory: {save_dir}")
    print(f"Verifier model: {model_name}")
    print_ollama_performance_profile(ollama_profile)

    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None

    iterable = records
    if tqdm:
        iterable = tqdm(
            records,
            total=len(records),
            unit="article",
            desc="Review",
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n{postfix}",
        )

    summary_counts = {"accepted": 0, "rejected": 0, "error": 0}

    for index, record in enumerate(iterable, start=1):
        pmid = record.get("pmid", "unknown")
        if tqdm:
            iterable.set_description(f"Review {index}/{len(records)} PMID {pmid}")
            iterable.set_postfix(status="working", refresh=False)
        else:
            print(f"\n[{index}/{len(records)}] PMID {pmid}")

        try:
            updated = review_prepared_full_text_record(record, model_name, ollama_options, save_dir)
            cleanup_temporary_fetched_file(updated)
            reviewed.append(final_json_record(updated))
            if str(updated.get("final_status", "")).startswith("accepted"):
                summary_counts["accepted"] += 1
            elif updated.get("final_status") == "error":
                summary_counts["error"] += 1
            else:
                summary_counts["rejected"] += 1
            if tqdm:
                review = updated.get("full_text_review") or {}
                iterable.set_postfix(
                    status=updated.get("final_status", "unknown"),
                    decision=review.get("decision", "-"),
                    ok=summary_counts["accepted"],
                    rej=summary_counts["rejected"],
                    err=summary_counts["error"],
                    refresh=False,
                )
            else:
                print("Final status:", format_final_status(updated))
        except KeyboardInterrupt:
            print("\nStopped by user.")
            break
        except Exception as exc:
            record["final_status"] = "error"
            record["full_text_error"] = str(exc)
            attach_review_summary(record)
            cleanup_temporary_fetched_file(record)
            reviewed.append(final_json_record(record))
            summary_counts["error"] += 1
            if tqdm:
                iterable.set_postfix(
                    ok=summary_counts["accepted"],
                    rej=summary_counts["rejected"],
                    err=summary_counts["error"],
                    refresh=False,
                )
            print("Agent review error:", exc)

        output_json.write_text(
            json.dumps(reviewed, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

    print(f"\nSaved final JSON to: {output_json}")
    return reviewed
