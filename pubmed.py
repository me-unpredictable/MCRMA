"""PubMed and PubMed Central metadata/API utilities

Author: Vishal Patel (me_Unpredictable)
Use: pubmed.py contains the pubmed and pubmed central metadata/api utilities for the medical case report mining pipeline.
"""

import re
import xml.etree.ElementTree as ET
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from utils import HEADERS, NCBI_EUTILS_BASE, NCBI_RATE_LIMITER, unique_items


# Use: extract a PubMed PMID from a PubMed URL.
# Args: url is any URL string; returns None when no PMID pattern is present.
def extract_pmid(url):
    match = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", url)
    return match.group(1) if match else None

# Use: make one rate-limited NCBI E-utilities GET request.
# Args: endpoint is an E-utilities file such as efetch.fcgi; params are query parameters; timeout is seconds.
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

# Use: find PubMed Central article IDs linked to one PubMed PMID.
# Args: pmid is the PubMed identifier as a string or integer-like value.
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

# Use: fetch the full PMC XML document for one PMC numeric ID.
# Args: pmc_id is the numeric part without the PMC prefix; timeout is configured inside ncbi_get.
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

# Use: flatten an XML element into clean single-spaced text.
# Args: element is an ElementTree element; child text is included.
def xml_text_content(element):
    return re.sub(r"\s+", " ", " ".join(element.itertext())).strip()

# Use: extract title, abstract, and body text from a PMC full-text XML document.
# Args: xml_text is raw PMC XML; reference lists and licensing sections are skipped.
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

    # Use: strip XML namespaces from tag names.
    # Args: tag is an ElementTree tag value, with or without a namespace.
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

# Use: collapse Google links to unique PubMed records and report cleanup counts.
# Args: search_entries is an in-memory list of search result dictionaries.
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
        "google_links_checked": total_links,
        "non_pubmed_links_skipped": non_pubmed_links,
        "duplicate_pubmed_pmid_links": duplicate_pmid_links,
        "unique_pubmed_records": len(pmids),
    }

    return list(pmids.values()), stats

# Use: fetch PubMed article XML metadata for one PMID.
# Args: pmid is the PubMed identifier to pass to efetch.fcgi.
def fetch_pubmed_xml(pmid):
    response = ncbi_get(
        "efetch.fcgi",
        {
            "db": "pubmed",
            "id": pmid,
            "retmode": "xml",
        },
        timeout=30,
    )
    return response.text

# Use: read text from the first XML child matching a path.
# Args: element is the XML parent; path is an ElementTree find path.
def first_text(element, path):
    found = element.find(path)
    return xml_text_content(found) if found is not None else ""

# Use: collect direct article identifiers such as DOI and PMCID from PubMed XML.
# Args: article is the PubmedArticle node; reference-list identifiers are intentionally ignored.
def article_ids(article):
    ids = {}
    for item in article.findall("PubmedData/ArticleIdList/ArticleId"):
        id_type = (item.attrib.get("IdType") or "").lower()
        value = xml_text_content(item)
        if id_type and value:
            ids[id_type] = value
    return ids

# Use: merge PubMed XML metadata into the pipeline record structure.
# Args: record is the current PMID record; xml_text is raw PubMed XML from efetch.
def pubmed_xml_to_record(record, xml_text):
    root = ET.fromstring(xml_text.encode("utf-8"))
    article_node = root.find(".//PubmedArticle")
    if article_node is None:
        raise ValueError("No PubmedArticle found in PubMed XML response")

    article = article_node.find(".//MedlineCitation/Article")
    if article is None:
        raise ValueError("No Article found in PubMed XML response")

    article_id_map = article_ids(article_node)
    doi = article_id_map.get("doi", "")
    pmcid = article_id_map.get("pmc", "")
    title = first_text(article, "ArticleTitle")
    abstract_parts = [
        xml_text_content(item)
        for item in article.findall("Abstract/AbstractText")
        if xml_text_content(item)
    ]
    publication_types = [
        xml_text_content(item)
        for item in article.findall("PublicationTypeList/PublicationType")
        if xml_text_content(item)
    ]
    journal = (
        first_text(article, "Journal/Title")
        or first_text(article, "Journal/ISOAbbreviation")
    )

    full_text_links = []
    if pmcid:
        add_link_once(
            full_text_links,
            "PubMed Central article",
            f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid.upper()}/",
            "pubmed_xml",
        )
    if doi:
        add_link_once(
            full_text_links,
            "DOI",
            f"https://doi.org/{doi}",
            "pubmed_xml",
        )

    add_link_once(
        full_text_links,
        "PubMed Central lookup",
        f"https://www.ncbi.nlm.nih.gov/pmc/?term={record['pmid']}",
        "pmc_lookup",
    )

    record.update(
        {
            "title": title,
            "abstract": " ".join(abstract_parts),
            "journal": journal,
            "doi": doi,
            "pmcid": pmcid.upper() if pmcid else "",
            "publication_types": publication_types,
            "full_text_links": full_text_links,
            "metadata_source": "pubmed_xml_api",
            "status": "fetched",
        }
    )
    return record

# Use: scrape optional PubMed page links that may not appear in XML metadata.
# Args: pubmed_url is the canonical PubMed page URL.
def fetch_pubmed_page_links(pubmed_url):
    response = requests.get(pubmed_url, headers=HEADERS, timeout=20)
    if response.status_code != 200:
        return []
    soup = BeautifulSoup(response.text, "html.parser")
    return extract_pubmed_full_text_links(pubmed_url, soup)

# Use: fetch PubMed metadata from XML and enrich it with extra page links.
# Args: record contains at least pmid and url; status/error fields are updated on failure.
def fetch_pubmed_page(record):
    try:
        xml_text = fetch_pubmed_xml(record["pmid"])
        record = pubmed_xml_to_record(record, xml_text)
        for link in fetch_pubmed_page_links(record["url"]):
            add_link_once(
                record["full_text_links"],
                link.get("text", ""),
                link.get("url", ""),
                link.get("source", "pubmed_page"),
            )
        return record

    except Exception as exc:
        record["status"] = "error"
        record["error"] = str(exc)
        return record

# Use: append a unique full-text link dictionary to a list.
# Args: links is mutated; text is the label; url is validated; source records where the link came from.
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

# Use: extract full-text, DOI, PDF, and PMC links from a PubMed HTML page.
# Args: pubmed_url resolves relative links; soup is a BeautifulSoup-parsed PubMed page.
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
