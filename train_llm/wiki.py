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

    Files are stored individually so interrupted collection can safely resume.
    Existing article IDs are skipped. The source manifest records attribution
    metadata separately from the training text.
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
        remaining = count - saved
        params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "random",
            "grnnamespace": 0,
            "grnlimit": 1,
            "grnfilterredir": "nonredirects",
            "prop": "extracts",
            "explaintext": 1,
            "exsectionformat": "plain",
            "redirects": 1,
            "maxlag": 5,
        }

        try:
            response = session.get(API_URL, params=params, timeout=(10, 35))
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"  Wikipedia request failed: {exc}")
            time.sleep(min(2 * attempts, 10))
            continue

        pages = payload.get("query", {}).get("pages", [])
        if isinstance(pages, dict):
            pages = list(pages.values())

        for page in pages:
            if saved >= count:
                break
            page_id = page.get("pageid")
            title = str(page.get("title", "")).strip()
            extract = str(page.get("extract", "")).strip()
            if page_id is None or not title or not extract:
                continue

            page_key = str(page_id)
            if page_key in existing_ids:
                continue

            lower_title = title.casefold()
            if "disambiguation" in lower_title or lower_title.startswith("list of "):
                continue

            extract = extract.replace("\x00", "")
            extract = re.sub(r"\r\n?", "\n", extract)
            extract = re.sub(r"\n{3,}", "\n\n", extract)
            if len(extract) < min_chars:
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

        # Request one page per call: MediaWiki random generators choose a random
        # starting page, then return a fixed sequence for larger limits.
        # One-page requests therefore give us genuinely fresh random starts.
        time.sleep(0.25)

    session.close()
    if saved < count:
        print(f"Collected {saved} of {count} requested articles.")
    else:
        print(f"Collected {saved} articles.")
    return saved
