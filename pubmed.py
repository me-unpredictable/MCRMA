"""PubMed and PubMed Central metadata/API utilities

Author: Vishal Patel (me_Unpredictable)
Use: pubmed.py contains the pubmed and pubmed central metadata/api utilities for the medical case report mining pipeline.
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from utils import CLEAN_RECORDS_JSON, HEADERS, NCBI_EUTILS_BASE, NCBI_RATE_LIMITER, unique_items


def extract_pmid(url):
    match = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", url)
    return match.group(1) if match else None

def ncbi_get(endpoint, params, timeout=30):
    NCBI_RATE_LIMITER.wait()
    response = requests.get(
        f"{NCBI_EUTILS_BASE}/{endpoint}",
        params=params,
        headers=HEADERS,
        timeout=timeout,
    )
    response.raise_for_status()
    return response

def get_pmc_ids_for_pmid(pmid):
    try:
        response = ncbi_get(
            "elink.fcgi",
            {
                "dbfrom": "pubmed",
                "db": "pmc",
                "id": pmid,
                "linkname": "pubmed_pmc",
                "retmode": "json",
            },
        )
        data = response.json()
    except Exception as exc:
        return [], str(exc)

    pmc_ids = []
    for linkset in data.get("linksets", []):
        for linksetdb in linkset.get("linksetdbs", []):
            for linked_id in linksetdb.get("links", []):
                clean_id = str(linked_id).strip()
                if clean_id and clean_id not in pmc_ids:
                    pmc_ids.append(clean_id)

    return pmc_ids, None

def fetch_pmc_xml(pmc_id):
    try:
        response = ncbi_get(
            "efetch.fcgi",
            {
                "db": "pmc",
                "id": pmc_id,
                "rettype": "full",
                "retmode": "xml",
            },
            timeout=45,
        )
        return response.text, None
    except Exception as exc:
        return "", str(exc)

def xml_text_content(element):
    return re.sub(r"\s+", " ", " ".join(element.itertext())).strip()

def extract_pmc_full_text(xml_text):
    if not xml_text.strip():
        return ""

    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except Exception:
        return ""

    sections = []
    wanted_leaf_tags = {"article-title", "abstract", "body"}
    skipped_tags = {"ref-list", "back", "permissions", "license", "journal-meta"}

    def clean_tag(tag):
        return tag.split("}", 1)[-1] if "}" in tag else tag

    for element in root.iter():
        tag = clean_tag(element.tag)
        if tag in skipped_tags:
            element.clear()

    for element in root.iter():
        tag = clean_tag(element.tag)
        if tag in wanted_leaf_tags:
            text = xml_text_content(element)
            if text:
                sections.append(text)

    return "\n\n".join(unique_items(sections)).strip()

def clean_pubmed_links(search_entries):
    pmids = {}
    total_links = 0
    non_pubmed_links = 0
    duplicate_pmid_links = 0

    for entry in search_entries:
        query = entry.get("query", "")
        for link in entry.get("links", []):
            total_links += 1
            pmid = extract_pmid(link)
            if pmid:
                if pmid in pmids:
                    duplicate_pmid_links += 1
                pmids[pmid] = {
                    "pmid": pmid,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "source_query": query,
                    "status": "pending",
                }
            else:
                non_pubmed_links += 1

    stats = {
        "google_unique_links_checked": total_links,
        "non_pubmed_links_skipped": non_pubmed_links,
        "duplicate_pubmed_article_links": duplicate_pmid_links,
        "unique_pubmed_records": len(pmids),
    }

    return list(pmids.values()), stats

def fetch_pubmed_page(record):
    try:
        response = requests.get(record["url"], headers=HEADERS, timeout=20)

        if response.status_code != 200:
            record["status"] = "fetch_error"
            record["error"] = f"HTTP {response.status_code}"
            return record

        soup = BeautifulSoup(response.text, "html.parser")

        title_tag = soup.select_one("h1.heading-title")
        abstract_tag = soup.select_one("div.abstract-content")
        journal_tag = soup.select_one("button.journal-actions-trigger")
        doi_tag = soup.select_one("span.citation-doi")

        full_text_links = extract_pubmed_full_text_links(record["url"], soup)

        record.update(
            {
                "title": title_tag.get_text(" ", strip=True) if title_tag else "",
                "abstract": abstract_tag.get_text(" ", strip=True) if abstract_tag else "",
                "journal": journal_tag.get_text(" ", strip=True) if journal_tag else "",
                "doi": doi_tag.get_text(" ", strip=True).replace("doi:", "").strip() if doi_tag else "",
                "publication_types": [
                    item.get_text(" ", strip=True)
                    for item in soup.select("div.publication-types button")
                ],
                "full_text_links": full_text_links,
                "status": "fetched",
            }
        )
        return record

    except Exception as exc:
        record["status"] = "error"
        record["error"] = str(exc)
        return record

def add_link_once(links, text, url, source=""):
    if not url:
        return

    clean_url = url.strip()
    if not clean_url:
        return

    if clean_url.startswith("//"):
        clean_url = "https:" + clean_url

    if not clean_url.startswith(("http://", "https://")):
        return

    if any(item["url"] == clean_url for item in links):
        return

    item = {
        "text": re.sub(r"\s+", " ", text or "").strip() or source or "Full text",
        "url": clean_url,
    }
    if source:
        item["source"] = source
    links.append(item)

def extract_pubmed_full_text_links(pubmed_url, soup):
    links = []

    selectors = [
        "div.full-text-links-list a[href]",
        "div.full-text-links a[href]",
        "div.full-text-links-dialog a[href]",
        "a.link-item[href]",
        "a.full-text-link[href]",
        "a[href*='pmc.ncbi.nlm.nih.gov']",
        "a[href*='doi.org']",
    ]

    for selector in selectors:
        for a_tag in soup.select(selector):
            href = urljoin(pubmed_url, a_tag.get("href", ""))
            text = a_tag.get_text(" ", strip=True)
            add_link_once(links, text, href, "pubmed_page")

    for attr in ("data-ga-action", "data-ga-label", "aria-label", "title"):
        for a_tag in soup.select(f"a[{attr}][href]"):
            label = a_tag.get(attr, "")
            if any(term in label.lower() for term in ("full text", "free full text", "pdf", "pmc", "publisher")):
                href = urljoin(pubmed_url, a_tag.get("href", ""))
                text = a_tag.get_text(" ", strip=True) or label
                add_link_once(links, text, href, "pubmed_link_attribute")

    for meta_name in ("citation_pdf_url", "citation_fulltext_html_url", "citation_doi"):
        for meta in soup.select(f"meta[name='{meta_name}'][content]"):
            content = meta.get("content", "").strip()
            if meta_name == "citation_doi" and content:
                content = f"https://doi.org/{content}"
            add_link_once(links, meta_name, urljoin(pubmed_url, content), "pubmed_meta")

    page_text = soup.get_text(" ", strip=True)
    for pmcid in sorted(set(re.findall(r"\bPMC\d+\b", page_text, flags=re.IGNORECASE))):
        add_link_once(
            links,
            "PubMed Central article",
            f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid.upper()}/",
            "pubmed_pmcid",
        )

    pmid = extract_pmid(pubmed_url)
    if pmid:
        add_link_once(
            links,
            "PubMed Central lookup",
            f"https://www.ncbi.nlm.nih.gov/pmc/?term={pmid}",
            "pmc_lookup",
        )

    links.sort(key=lambda item: 0 if "pmc.ncbi.nlm.nih.gov" in item["url"] else 1)
    return links

def fetch_pubmed_records(search_entries):
    records, stats = clean_pubmed_links(search_entries)

    print("\nPubMed link cleanup summary:")
    print(f"Unique Google links checked: {stats['google_unique_links_checked']}")
    print(f"Non-PubMed links skipped: {stats['non_pubmed_links_skipped']}")
    print(f"Duplicate PubMed article links skipped: {stats['duplicate_pubmed_article_links']}")
    print(f"Unique PubMed records found: {stats['unique_pubmed_records']}")

    fetched_records = []
    total_records = len(records)

    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None

    if tqdm:
        progress = tqdm(
            records,
            total=total_records,
            unit="article",
            desc="Fetching PubMed",
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        )
        for index, record in enumerate(progress, start=1):
            pmid = record.get("pmid", "unknown")
            progress.set_description(f"Fetching PubMed {index}/{total_records} PMID {pmid}")
            fetched_records.append(fetch_pubmed_page(record))
    else:
        for index, record in enumerate(records, start=1):
            pmid = record.get("pmid", "unknown")
            print(f"[{index}/{total_records}] Fetching PMID {pmid}")
            fetched_records.append(fetch_pubmed_page(record))

    Path(CLEAN_RECORDS_JSON).write_text(
        json.dumps(fetched_records, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved PubMed metadata to {CLEAN_RECORDS_JSON}.")
    return fetched_records
