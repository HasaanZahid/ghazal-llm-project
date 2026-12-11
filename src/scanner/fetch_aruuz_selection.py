"""Download aruuz.com's curated poems for every listed meter, as a meter-labelled test set."""
import html
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

BASE_URL = "https://aruuz.com"
METERS_LIST_URL = BASE_URL + "/resources/meterslist"
METER_PAGE_URL = BASE_URL + "/selection/meters?meter="
USER_AGENT = "ghazal-research-client"
SECONDS_BETWEEN_CALLS = 2.0
TIMEOUT_SECONDS = 60
RETRIES = 3
RAW_DIR = Path("data/raw/aruuz_selection")      # cached pages, so re-runs fetch nothing
OUT_PATH = Path("data/processed/aruuz_selection.jsonl")
SEPARATOR_LINES = {"☆ ☆ ☆", "☆☆☆"}

METER_ROW = re.compile(
    r"href='/selection/meters\?meter=([^']*)'>[^<]*</a>\s*</td>\s*<td>\s*([^<]*?)\s*</td>")
CARD = re.compile(r'<div class="card border-bottom-0" id="([^"]+)">')
BADGE = re.compile(r'<span class="badge badge-info">([^<]*)</span>')
AUTHOR = re.compile(r'class="avatar float-left urdu-medium pl-1">([^<]*)</a>')
LINE = re.compile(r"<tr><td>(.*?)</td></tr>", re.S)
AFAIL = re.compile(r'<p class="urdu-small text-secondary text-center">([^<]*)</p>')

_last_call = 0.0


def fetch(url: str, cache_file: Path) -> str:
    """Page text from the cache, or from the site with polite pacing."""
    global _last_call
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(RETRIES + 1):
        # Back off a little more after each failure.
        wait = SECONDS_BETWEEN_CALLS * (attempt + 1)
        time.sleep(max(0.0, _last_call + wait - time.time()))
        _last_call = time.time()
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                try:
                    body = response.read()
                except http.client.IncompleteRead as error:
                    # The server often drops the connection after sending the whole page.
                    body = error.partial
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            continue  # the server sometimes drops the TLS handshake; try again
        text = body.decode("utf-8", errors="replace")
        if "</html>" in text:
            cache_file.write_text(text, encoding="utf-8")
            return text
    raise RuntimeError(f"page never arrived complete: {url}")


def clean(text: str) -> str:
    """Unescape HTML and collapse whitespace."""
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def parse_meter_list(page: str) -> list[tuple[str, str]]:
    """(meter name, afail with diacritics) for every meter on the list page."""
    return [(clean(name), clean(afail)) for name, afail in METER_ROW.findall(page)]


def parse_poems(page: str) -> list[dict]:
    """Every poem card on a meter page: id, type, poet, misras shown and the afail."""
    starts = [(m.start(), m.group(1)) for m in CARD.finditer(page)]
    poems = []
    for n, (start, poem_id) in enumerate(starts):
        chunk = page[start: starts[n + 1][0] if n + 1 < len(starts) else len(page)]
        lines = [clean(line) for line in LINE.findall(chunk)]
        badge, author, afail = BADGE.search(chunk), AUTHOR.search(chunk), AFAIL.search(chunk)
        poems.append({
            "id": poem_id,
            "type": clean(badge.group(1)) if badge else "",
            "poet": clean(author.group(1)) if author else "",
            "afail": clean(afail.group(1)) if afail else "",
            "misras": [line for line in lines if line and line not in SEPARATOR_LINES],
        })
    return poems


def main() -> None:
    """Fetch the meter list and each meter's page; write one poem per line."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    meters = parse_meter_list(fetch(METERS_LIST_URL, RAW_DIR / "meterslist.html"))
    stats: Counter = Counter()
    seen: set[str] = set()
    with OUT_PATH.open("w", encoding="utf-8") as out:
        for n, (name, afail) in enumerate(meters, 1):
            page = fetch(METER_PAGE_URL + urllib.parse.quote(name), RAW_DIR / f"meter_{n:02d}.html")
            for poem in parse_poems(page):
                stats["poems_listed"] += 1
                if poem["id"] in seen:
                    stats["skip_duplicate"] += 1
                    continue
                seen.add(poem["id"])
                poem.update({"meter_name": name, "meter_afail": afail})
                out.write(json.dumps(poem, ensure_ascii=False) + "\n")
                stats["poems_kept"] += 1
                stats["misras"] += len(poem["misras"])
                stats[f"type:{poem['type']}"] += 1
    print(f"meters: {len(meters)}")
    for key, value in sorted(stats.items()):
        print(f"  {key:24s} {value}")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
