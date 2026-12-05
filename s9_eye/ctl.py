"""Talk to the S9's Android IP Camera HTTP API with the stored login.

    python3 ctl.py "/?camera=front&resolution=1280x720&fps=8"
    python3 ctl.py /info.json
"""
import base64
import os
import ssl
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kitchen_voice"))
from house import secret  # noqa: E402
from stations import station  # noqa: E402

# The phone camera of a station (stations.yaml), by default the bedroom: its
# app's HTTP API is on port 4444 of the address in `eye_direct`.
STATION = station(os.environ.get("IRIS_STATION", "bedroom"))
HOST = f"https://{urllib.parse.urlparse(STATION.eye_direct).hostname}:4444"


def password() -> str:
    return secret(STATION.eye_secret)


def get(path: str, timeout: float = 15) -> bytes:
    req = urllib.request.Request(HOST + path)
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{urllib.parse.urlparse(STATION.eye_direct).username or 'iris'}:{password()}".encode()).decode())
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return r.read()


if __name__ == "__main__":
    body = get(sys.argv[1])
    sys.stdout.write(body.decode(errors="replace") if len(body) < 20000 else f"<{len(body)} bytes>\n")
