from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import requests


API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "TrainLLM/1.0 (local educational language-model training tool)"


def article_files(articles_dir: Path) -> list[Path]:
    return sorted(articles_dir.glob("article_*.txt"))


def iter_article_texts(articles_dir: Path) -> Iterable[str]:
    for path in article_files(articles_dir):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        if text.strip():
            yield text


def collect_random_articles(data_dir: Path, count: int, min_chars: int = 500) -> int:
    """Download up to count random English Wikipedia plaintext articles.

    Random-page selection and plaintext extraction are separate API requests:
    MediaWiki's TextExtracts module cannot be used as a generator. Files are
    stored individually so interrupted collection can safely resume.
    """
    if count <= 0:
        return 0

    articles_dir = data_dir / "articles"
    articles_dir.mkdir(parents=True, exist_ok=True)
    manifest = data_dir / "sources.jsonl"
    existing_ids = {
        path.stem.removeprefix("article_")
        for path in article_files(articles_dir)
    }

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    saved = 0
    attempts = 0
    max_attempts = max(8, count * 5)

    print(f"Collecting up to {count} random English Wikipedia articles...")
    while saved < count and attempts < max_attempts:
        attempts += 1

        # Ask for one fresh random main-namespace page. The API's random module
        # returns a fixed sequence after its random starting page, so requesting
        # one result avoids accidentally collecting a long sequential run.
        random_params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "list": "random",
            "rnnamespace": 0,
            "rnfilterredir": "nonredirects",
            "rnlimit": 1,
            "maxlag": 5,
        }
        try:
            response = session.get(API_URL, params=random_params, timeout=(10, 35))
            response.raise_for_status()
            random_payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"  Random-page request failed: {exc}")
            time.sleep(min(2 * attempts, 10))
            continue

        random_pages = random_payload.get("query", {}).get("random", [])
        if not random_pages:
            time.sleep(0.25)
            continue

        random_page = random_pages[0]
        page_id = random_page.get("id")
        if page_id is None:
            page_id = random_page.get("pageid")
        if page_id is None:
            continue
        page_key = str(page_id)
        if page_key in existing_ids:
            time.sleep(0.2)
            continue

        # TextExtracts returns plaintext extracts but is not a query generator,
        # so request the selected page by page ID in a second API call.
        extract_params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "extracts",
            "explaintext": 1,
            "exsectionformat": "plain",
            "pageids": page_key,
            "maxlag": 5,
        }
        try:
            response = session.get(API_URL, params=extract_params, timeout=(10, 45))
            response.raise_for_status()
            extract_payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"  Plaintext extract request failed for page {page_key}: {exc}")
            time.sleep(min(2 * attempts, 10))
            continue

        pages = extract_payload.get("query", {}).get("pages", [])
        if isinstance(pages, dict):
            pages = list(pages.values())
        if not pages:
            continue
        page = pages[0]

        title = str(page.get("title") or random_page.get("title") or "").strip()
        extract = str(page.get("extract", "")).strip()
        if not title or not extract:
            continue

        lower_title = title.casefold()
        if "disambiguation" in lower_title or lower_title.startswith("list of "):
            existing_ids.add(page_key)
            time.sleep(0.2)
            continue

        extract = extract.replace("\x00", "")
        extract = re.sub(r"\r\n?", "\n", extract)
        extract = re.sub(r"\n{3,}", "\n\n", extract)
        if len(extract) < min_chars:
            existing_ids.add(page_key)
            time.sleep(0.2)
            continue

        article_text = f"Article: {title}\n\n{extract}\n"
        destination = articles_dir / f"article_{page_key}.txt"
        temporary = destination.with_suffix(".txt.tmp")
        try:
            temporary.write_text(article_text, encoding="utf-8")
            temporary.replace(destination)
            source_record = {
                "pageid": int(page_id),
                "title": title,
                "url": f"https://en.wikipedia.org/?curid={page_id}",
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "source": "English Wikipedia",
                "license_note": "Wikipedia text is generally available under CC BY-SA and GFDL; check the article history and reuse terms.",
            }
            with manifest.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(source_record, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"  Could not save {title!r}: {exc}")
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            continue

        existing_ids.add(page_key)
        saved += 1
        print(f"  [{saved}/{count}] {title}")
        # Keep requests polite and avoid hammering the public API.
        time.sleep(0.25)

    session.close()
    if saved < count:
        print(f"Collected {saved} of {count} requested articles.")
    else:
        print(f"Collected {saved} articles.")
    return saved
