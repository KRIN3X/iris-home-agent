"""Finding a YouTube video to put on a television.

YouTube's own results page, read the way a browser gets it: there is no API
key in this house, and the page carries the results as JSON (ytInitialData).
Only videos with a length are kept, which leaves out live streams, channels
and playlists; Shorts have no length on the results page either.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

SEARCH = "https://www.youtube.com/results?"
# The consent cookie skips Google's EU consent page, which has no results.
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept-Language": "it-IT,it;q=0.9,en;q=0.8", "Cookie": "SOCS=CAI; CONSENT=YES+"}
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_DATA = re.compile(r"var ytInitialData = (\{.*?\});</script>", re.S)


def parse(html: str) -> list[dict]:
    """The videos on a results page, in YouTube's order."""
    found = _DATA.search(html)
    if not found:
        return []
    out: list[dict] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            if video := node.get("videoRenderer"):
                vid = video.get("videoId") or ""
                length = (video.get("lengthText") or {}).get("simpleText")
                if VIDEO_ID.fullmatch(vid) and length:
                    out.append({
                        "id": vid,
                        "title": "".join(r.get("text", "") for r in (video.get("title") or {}).get("runs", [])),
                        "length": length,
                        "channel": ((video.get("ownerText") or {}).get("runs") or [{}])[0].get("text", ""),
                    })
                return
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(found.group(1)))
    return out


def search(query: str, timeout: float = 10.0) -> list[dict]:
    url = SEARCH + urllib.parse.urlencode({"search_query": query, "hl": "it", "gl": "IT"})
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return parse(response.read().decode("utf-8", "replace"))
