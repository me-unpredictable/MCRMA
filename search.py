"""Google search discovery utilities that collect candidate PubMed links

Author: Vishal Patel (me_Unpredictable)
Use: search.py contains the google search discovery utilities that collect candidate pubmed links for the medical case report mining pipeline.
"""

import re
import time
import urllib.parse
from pathlib import Path

from bs4 import BeautifulSoup

from utils import GOOGLE_PROFILE_DIR, HEADERS


# Use: build the Google query that targets PubMed case-report pages.
# Args: disease is the user-supplied disease name, such as "tuberculosis" or "hypertension".
def build_google_query(disease):
    return f'site:pubmed.ncbi.nlm.nih.gov {disease} "case report"'

# Use: pause for manual completion if Google shows a bot or human verification page.
# Args: page is a Playwright page already loaded with Google results.
def wait_if_google_human_check(page):
    human_check_terms = [
        "Our systems have detected unusual traffic",
        "I'm not a robot",
        "reCAPTCHA",
        "To continue, please type the characters",
    ]

    try:
        page_text = page.locator("body").inner_text(timeout=5000)
    except Exception:
        page_text = ""

    if any(term.lower() in page_text.lower() for term in human_check_terms):
        print("\nGoogle human verification detected.")
        print("Complete the verification check in the browser window.")
        print("After completing it, press ENTER here to continue...\n")
        input()
        page.wait_for_load_state("domcontentloaded")
        time.sleep(2)

# Use: extract candidate result links from a Google results HTML page.
# Args: html is the current Google page source; links are canonicalised before returning.
def extract_google_result_links(html):
    soup = BeautifulSoup(html, "html.parser")
    links = []

    for h3 in soup.select("h3"):
        a_tag = h3.find_parent("a")
        if a_tag:
            href = clean_google_href(a_tag.get("href", ""))
            if is_search_result_link(href):
                links.append(href)

    for a_tag in soup.select("a"):
        href = clean_google_href(a_tag.get("href", ""))
        if is_search_result_link(href):
            links.append(href)

    return links

# Use: unwrap Google redirect URLs and canonicalise the destination.
# Args: href is a raw href from a result anchor, possibly starting with /url?q=.
def clean_google_href(href):
    if href.startswith("/url?q="):
        href = href.split("/url?q=", 1)[1].split("&", 1)[0]
        href = urllib.parse.unquote(href)
    return canonicalize_search_url(href)

# Use: normalise search result URLs so duplicate PubMed fragments collapse to one PMID URL.
# Args: url is a raw or decoded URL; PubMed URLs become https://pubmed.ncbi.nlm.nih.gov/<PMID>/.
def canonicalize_search_url(url):
    pmid_match = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", url)
    if pmid_match:
        return f"https://pubmed.ncbi.nlm.nih.gov/{pmid_match.group(1)}/"

    parsed = urllib.parse.urlsplit(url)
    if not parsed.scheme or not parsed.netloc:
        return url

    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, parsed.query, "")
    )

# Use: filter out Google-owned or irrelevant result URLs.
# Args: href is a canonical URL; only non-Google HTTP(S) links are accepted.
def is_search_result_link(href):
    if not href.startswith("http"):
        return False

    noise_domains = [
        "google.com",
        "googleadservices.com",
        "gstatic.com",
        "youtube.com",
        "support.google.com",
        "accounts.google.com",
    ]
    return not any(domain in href for domain in noise_domains)

# Use: collect Google result links with a visible or headless Playwright browser.
# Args: query is searched; max_results/max_pages limit work; headless toggles browser UI; profile_dir stores Google cookies.
def google_search(query, max_results=200, max_pages=20, headless=False, profile_dir=GOOGLE_PROFILE_DIR):
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("Playwright is required for Google searching. Install it with: pip install playwright") from exc

    links = []
    seen_links = set()
    raw_link_count = 0
    exact_duplicate_count = 0

    with sync_playwright() as p:
        profile_path = Path(profile_dir)
        profile_path.mkdir(parents=True, exist_ok=True)
        browser = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_path),
            headless=headless,
            user_agent=HEADERS["User-Agent"],
            locale="en-US",
            timezone_id="America/New_York",
            viewport={"width": 1366, "height": 768},
            screen={"width": 1366, "height": 768},
            device_scale_factor=1,
            is_mobile=False,
            has_touch=False,
            args=[
                "--no-first-run",
                "--disable-dev-shm-usage",
            ],
        )
        page = browser.pages[0] if browser.pages else browser.new_page()
        page.set_extra_http_headers(
            {
                "Accept-Language": "en-US,en;q=0.9",
                "DNT": "1",
            }
        )

        try:
            for page_num in range(max_pages):
                start = page_num * 10
                search_url = (
                    "https://www.google.com/search?q="
                    + urllib.parse.quote(query)
                    + f"&start={start}"
                )

                print(f"\nOpening Google results page {page_num + 1}: {search_url}")
                time.sleep(1.5 + min(page_num, 3) * 0.5)
                page.goto(search_url, wait_until="domcontentloaded")
                wait_if_google_human_check(page)
                page.mouse.move(220 + page_num * 7, 260 + page_num * 5)
                time.sleep(3.0 + min(page_num, 4) * 0.75)

                page_candidates = extract_google_result_links(page.content())
                raw_link_count += len(page_candidates)
                page_links_before = len(links)
                page_duplicate_count = 0

                for link in page_candidates:
                    if link not in seen_links:
                        links.append(link)
                        seen_links.add(link)
                    else:
                        exact_duplicate_count += 1
                        page_duplicate_count += 1

                    if len(links) >= max_results:
                        break

                new_links = len(links) - page_links_before
                print(f"Raw result links on page: {len(page_candidates)}")
                print(f"Duplicate canonical links on page: {page_duplicate_count}")
                print(f"Collected {new_links} new unique links from page {page_num + 1}")
                print(f"Total raw result links seen: {raw_link_count}")
                print(f"Total duplicate canonical links skipped: {exact_duplicate_count}")
                print(f"Total unique canonical links kept: {len(links)}")

                if len(links) >= max_results:
                    print("\nMaximum result limit reached.")
                    break
                if not page_candidates:
                    print("\nNo result links found on this page. Stopping search.")
                    break
        finally:
            browser.close()

    print("\nGoogle link summary:")
    print(f"Raw result links found: {raw_link_count}")
    print(f"Duplicate canonical links skipped: {exact_duplicate_count}")
    print(f"Unique canonical links kept for PubMed review: {len(links)}")

    return links

# Use: count all links across in-memory search result entries.
# Args: search_entries is a list of dictionaries with a links list.
def count_links_in_search_entries(search_entries):
    return sum(len(entry.get("links", [])) for entry in search_entries)
