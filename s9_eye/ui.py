"""Drive the S9's screen over ADB: list what is on it, tap things by label.

    python3 ui.py dump
    python3 ui.py tap "Enable RTSP"
    python3 ui.py tapid settingsButton
    python3 ui.py sh "input keyevent KEYCODE_BACK"
    python3 ui.py edits
"""
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kitchen_voice"))
import config  # noqa: E402
from stations import station  # noqa: E402

# The station whose phone this drives (stations.yaml), by default the bedroom.
STATION = station(os.environ.get("IRIS_STATION", "bedroom"))
ADB = [str(config.path("adb") or "adb"), "-s", STATION.adb]


def shell(cmd: str) -> str:
    return subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=30).stdout


def nodes() -> list[dict]:
    xml = shell("uiautomator dump /sdcard/ui.xml >/dev/null && cat /sdcard/ui.xml; rm -f /sdcard/ui.xml")
    out = []
    for m in re.finditer(r"<node [^>]*>", xml):
        attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', m.group(0)))
        x1, y1, x2, y2 = map(int, re.findall(r"\d+", attrs.get("bounds", "[0,0][0,0]")))
        attrs["center"] = ((x1 + x2) // 2, (y1 + y2) // 2)
        out.append(attrs)
    return out


def show() -> None:
    for n in nodes():
        rid = n.get("resource-id", "").split("/")[-1]
        if n.get("text") or n.get("content-desc") or n.get("checkable") == "true":
            text = "<hidden>" if n.get("password") == "true" or n.get("resource-id", "").endswith("/edit") else n.get("text", "")
            print(f"{rid:28} | {text[:70]:70} | {n.get('content-desc', '')[:20]:20} | "
                  f"checked={n.get('checked')} | {n['center']}")


def tap(match, by="text") -> None:
    for n in nodes():
        value = n.get("resource-id", "").split("/")[-1] if by == "id" else n.get("text", "")
        if value == match:
            x, y = n["center"]
            shell(f"input tap {x} {y}")
            print(f"tapped {match!r} at {x},{y}")
            return
    sys.exit(f"not on screen: {match!r}")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "dump":
        show()
    elif action == "tap":
        tap(sys.argv[2])
    elif action == "tapid":
        tap(sys.argv[2], by="id")
    elif action == "sh":
        print(shell(sys.argv[2]), end="")
    elif action == "edits":
        print([len(n.get("text", "")) for n in nodes() if n.get("class") == "android.widget.EditText"])
