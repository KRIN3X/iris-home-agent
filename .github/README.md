# Iris

A voice assistant for a home. An Echo Show in the kitchen and an Android phone
in a bedroom act as stations (microphone, speaker, screen, camera), and a
server talks to Gemini Live (or OpenAI Realtime) with tools for Home
Assistant devices, timers, music, the cameras, reminders, errands, memory and
a household agent (Hermes). A web portal shows the household, the history and
the settings, and has a text terminal to Iris.

## Layout

| Folder | What it is |
|---|---|
| `kitchen_voice/` | The assistant: `server.py` (web server and WebRTC), `bot.py` (pipeline and prompt), `tools.py` (the model's tools), `devices.py` (Home Assistant), `config.py` and `roles.py` (the household's config), and the rest. `test_*.py` are the tests. |
| `kitchen_voice/config.example/` | A complete, fictional household to start from. |
| `iris_portal/` | The household's web portal: people, history, settings, cameras. |
| `iris_station/` | The Android app that turns a phone into a station. |
| `s9_eye/` | Scripts for a station phone's camera. |
| `systemd/` | User service templates; `install.sh` fills in the paths. |

## What it needs

- Linux with Python 3.11 or newer, and systemd for running it as a service.
- **Home Assistant**, with a long-lived access token. The devices Iris can
  control are whatever Home Assistant has, room by room.
- A **Gemini** API key (or OpenAI's, for the realtime fallback).
- Optional, each adding tools: **Frigate** with face recognition (who is in
  the kitchen, the camera tools, the briefings), **go2rtc** (camera streams),
  the **Hermes** household agent and its **WhatsApp** bridge (errands and
  messages to the owner), a **wyoming-openwakeword** service (the wake word),
  and a `play-on-tv` script for casting to televisions (see below).

## Installing

```sh
git clone <this repository> iris && cd iris
./install.sh
```

It creates the virtual environment, installs the packages, downloads the
speaker-recognition model, copies the example household to `~/.config/iris`,
creates an empty owner-only `~/.ka_secrets`, and installs the two systemd user
services. Then edit the config (below), put the keys in, and start it:

```sh
systemctl --user enable --now kitchen-voice iris-portal
```

The stations open `http://<server>:7860/?at=<station id>`. After a `git pull`,
run `./install.sh` again and restart both services. It never overwrites the
config, the secrets or installed units.

## Configuration

Everything that belongs to one house lives in `~/.config/iris` (or the folder
`IRIS_CONFIG` names), outside the code, so updates never touch it. Each file
in `config.example/` documents itself:

| File | What it says |
|---|---|
| `household.yaml` | The city and language, service addresses, Frigate camera names, Home Assistant entities, televisions, paths, and the roles: the owner's nickname, the elder Iris looks after, a carer, and notes about the elder that go into Iris's instructions. Anything left out takes the default in `config.py`. |
| `access.yaml` | The owner, which rooms anyone may control, room names and the words people use for them. |
| `stations.yaml` | One entry per station: its room, what it is, its camera and wake word. |
| `people.yaml` | Who lives there, as Frigate labels them: what to call them, languages, character, care notes, routines. The portal edits it. |
| `never_remember.txt` | Names Iris must never learn or store, one per line. |

What the household generates (conversations, memories, habits, errands,
voiceprints, wake-word recordings) is kept beside the code by default, or in
the folder `IRIS_DATA` names. None of it is committed: `.gitignore` is an
allow-list.

Keys are read from `~/.ka_secrets`, one `NAME=value` per line:

- `HA_TOKEN`: the Home Assistant token
- `GOOGLE_API_KEY`: Gemini
- `OPENAI_API_KEY`: OpenAI (fallback voice model, and the voice tests)
- `HERMES_API_KEY`: the household agent, if there is one
- `RELAY_PASSWORD`: go2rtc's login, if it has one
- one per station phone camera, named by `eye_secret` in `stations.yaml`

**Televisions.** `play-on-tv` is a script of your own, called as
`play-on-tv --tv <cast name> <link or search>`, that puts a YouTube video or a
page on the named TV (for example with `catt`). Without it, a YouTube video
still opens over Home Assistant's Android TV ADB on a TV with `adb: true`;
anything else reports that it failed.

**Fonts.** The portal and the display are designed around Collapse and Rules
(Blaze Type) and Mondwest (Pangram Pangram), which are commercial and not
included. With licensed copies, put `Collapse-Regular.woff2`,
`Collapse-Bold.woff2`, `RulesCompressed-Regular.woff2`,
`RulesCompressed-Medium.woff2`, `RulesExpanded-Regular.woff2`,
`RulesExpanded-Bold.woff2` and `Mondwest-Regular.woff2` in
`iris_portal/static/fonts/`, and `Mondwest-Regular.woff2` and
`RulesCompressed-Regular.woff2` in `kitchen_voice/fonts/`. Without them the
pages use the system's sans-serif.

## Limits worth knowing

- Iris speaks **English and Italian**. The language rules, many example
  phrases and the "salty" character's swearing are written for those two.
- The **kitchen** is the main room: the camera, the briefings and the
  presence logic assume the camera that sees the kitchen station.
- One **owner**, who alone may set rules, read conversation reports and get
  alerts, and at most one **elder** with care instructions.
- `household.yaml`, and the owner's and roles' names in Iris's instructions,
  are read when the services start: restart them after changing those.
  People, stations and room access are re-read when their files change.

## Tests

```sh
cd kitchen_voice
.venv/bin/python test_household.py   # and the other test_*.py
```

Each test runs against `config.example`, never the house's own config, and
calls no real device. Most need no network or key. `test_voice_tap.py` and
`test_voice_teach.py` synthesise speech with OpenAI (cached after the first
run); `test_briefing.py`, `test_end_tool.py`, `test_errand_voice.py`,
and `test_household_voice.py` put the real prompt and tools to OpenAI's
realtime model; run those one at a time. `test_e2e_webrtc.py` talks to a
second server started with throwaway state, as its docstring shows.

## License

MIT, see `LICENSE`. The fonts above are not covered by it.
