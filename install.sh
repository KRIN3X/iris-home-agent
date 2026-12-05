#!/bin/sh
# Sets Iris up on this machine, or brings an existing install up to date.
#
#   ./install.sh
#
# Safe to run again after every `git pull`: it updates the Python packages and
# never overwrites the household's config, the secrets file or systemd units
# that already exist.
set -eu

REPO=$(cd "$(dirname "$0")" && pwd)
CONFIG=${IRIS_CONFIG:-$HOME/.config/iris}
SECRETS=$HOME/.ka_secrets
UNITS=$HOME/.config/systemd/user
PYTHON=${PYTHON:-python3}

say() { printf '%s\n' "$*"; }

"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
    say "Iris needs Python 3.11 or newer; set PYTHON=python3.13 (or similar) and run again."
    exit 1
}

say "Python packages..."
cd "$REPO/kitchen_voice"
[ -x .venv/bin/python ] || "$PYTHON" -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt

SPEAKER=models/wespeaker_en_voxceleb_resnet34_LM.onnx
if [ ! -e "$SPEAKER" ]; then
    say "Speaker recognition model..."
    mkdir -p models
    curl -fsSL -o "$SPEAKER.part" \
        https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx
    if echo "e9848563da86f263117134dfd7ad63c92355b37de492b55e325400c9d9c39012  $SPEAKER.part" | sha256sum -c --quiet -; then
        mv "$SPEAKER.part" "$SPEAKER"
    else
        rm -f "$SPEAKER.part"
        say "The speaker model did not download intact; Iris runs without telling voices apart."
    fi
fi

if [ -e "$CONFIG" ]; then
    say "Config: $CONFIG is already there, left as it is."
else
    say "Config: copying the example household to $CONFIG."
    mkdir -p "$CONFIG"
    cp "$REPO"/kitchen_voice/config.example/* "$CONFIG"/
    chmod 700 "$CONFIG"
    chmod 600 "$CONFIG"/*
    NEW_CONFIG=1
fi

if [ ! -e "$SECRETS" ]; then
    say "Secrets: creating an empty $SECRETS (owner-only)."
    umask 077
    cat > "$SECRETS" <<'EOF'
# Keys for Iris, one NAME=value per line. Never commit this file.
# HA_TOKEN=          Home Assistant long-lived access token
# GOOGLE_API_KEY=    Gemini
# OPENAI_API_KEY=    OpenAI (fallback voice model, tests)
# HERMES_API_KEY=    the household agent, if there is one
# RELAY_PASSWORD=    go2rtc, if its streams need a login
EOF
fi

mkdir -p "$UNITS"
for template in "$REPO"/systemd/*.service; do
    unit=$(basename "$template")
    if [ -e "$UNITS/$unit" ]; then
        say "systemd: $unit is already installed, left as it is."
    else
        sed "s|@REPO@|$REPO|g" "$template" > "$UNITS/$unit"
        say "systemd: installed $unit."
    fi
done
systemctl --user daemon-reload 2>/dev/null || true

say ""
if [ "${NEW_CONFIG:-}" ]; then
    say "Next: edit the files in $CONFIG for this house (start with household.yaml,"
    say "access.yaml and people.yaml), put the keys in $SECRETS, then:"
else
    say "Done. To (re)start Iris:"
fi
say "  systemctl --user enable --now kitchen-voice iris-portal"
say "  systemctl --user restart kitchen-voice iris-portal   # after an update"
