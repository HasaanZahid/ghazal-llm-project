"""Client for the public aruuz.com scansion API, with a local cache and polite pacing."""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from scanner.syllabify import LONG, SHORT, Syllable

API_URL = "https://aruuz.com/api/default/getTaqti/"  # the text goes in the path (documented form)
USER_AGENT = "ghazal-research-client"
SECONDS_BETWEEN_CALLS = 1.0
TIMEOUT_SECONDS = 30
RETRIES = 2  # the server sometimes answers 502 "try again"
CODE_WEIGHTS = {"=": (LONG,), "-": (SHORT,), "x": (SHORT, LONG)}


class AruuzClient:
    """Fetch aruuz.com scansions, caching every answer in a JSON file."""

    def __init__(self, cache_path: Path):
        """Load the cache so repeated runs never ask for the same line twice."""
        self.cache_path = cache_path
        self.cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        self.last_call = 0.0

    def taqti(self, line: str) -> list[dict]:
        """Every meter reading aruuz.com gives for one line ([] if it finds none)."""
        if line not in self.cache:
            self.cache[line] = self._fetch(line)
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
        return self.cache[line]

    def _fetch(self, line: str) -> list[dict]:
        """One API call, paced and retried; errors become an empty result."""
        url = API_URL + urllib.parse.quote(line)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        for _ in range(RETRIES + 1):
            time.sleep(max(0.0, self.last_call + SECONDS_BETWEEN_CALLS - time.time()))
            self.last_call = time.time()
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                    data = json.loads(response.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                continue
            # One reading comes back as an object, several as a list, none as {"Result": "ERROR"}.
            readings = data if isinstance(data, list) else [data]
            return [r for r in readings if "codes" in r]
        return []


def codes_to_syllables(codes: list[str]) -> list[Syllable]:
    """Aruuz per-word codes ("=-=", ...) as syllables our matcher understands."""
    syllables = []
    for word_code in codes:
        for ch in word_code:
            weights = CODE_WEIGHTS.get(ch)
            if weights is None:
                continue  # unknown marks are skipped rather than guessed
            syllables.append(Syllable(ch, weights[-1], flexible=len(weights) > 1))
    return syllables
