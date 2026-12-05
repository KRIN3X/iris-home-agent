#!/usr/bin/env python3
"""Build the Colab notebook that trains the "Iris" wake word.

Written as a generator rather than a hand-edited .ipynb because a notebook is
a JSON file with the code buried in escaped string arrays, which is miserable
to review and worse to correct.

The steps follow openWakeWord's own `automatic_model_training.ipynb`. Two
things are added to it, and both exist because of this particular kitchen:

1. **Italian positives.** The official pipeline generates samples with an
   English speaker-mixing model, so a model trained by it hears EYE-ris and
   not EE-ris. Nonno has no English. But training has three separate stages,
   and the augmentation stage simply globs `positive_train/*.wav` — so
   Italian clips generated with ordinary Piper voices can be dropped in
   beside the English ones and the result is one model that answers to both.

2. **Negatives chosen for the house.** Above all the household's own names,
   and most of all one that ends in the same sound as Iris (a Chris, a Doris)
   and is said in the kitchen many times a day.

    python3 docs/make_iris_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Training the "Iris" wake word

Produces `iris.tflite`, a wake word model for the kitchen assistant, trained to
answer to **both** pronunciations: English *EYE-ris* and Italian *EE-ris*.

## Before you start

**Runtime → Change runtime type → T4 GPU.** Without a GPU the sample generation
step takes hours rather than minutes.

Then **Runtime → Run all** and leave it. Roughly:

| step | time |
| --- | --- |
| setup and downloads | ~15 min |
| English samples | ~50 min |
| Italian samples | ~10 min |
| augmentation | ~15 min |
| training | ~30 min |

The last cell downloads `iris.tflite`. Put it in
`homelab/wyoming-openwakeword/data/` and follow the instructions at the bottom.

## Why this notebook is not the stock one

**"Iris" is a hard wake word**, and worth knowing why before trusting the
result. Every model openWakeWord ships — `alexa`, `hey_jarvis`, `hey_mycroft`,
`hey_rhasspy`, `okay_nabu` — is three syllables or more. "Iris" is two. Short
words collide with ordinary speech far more often, and this one is also a
common noun in both languages (the eye, the flower) and a common Italian given
name. So this is tuned harder against false positives than the defaults are,
and it will still need the runtime threshold tuning described at the end.

**Two pronunciations, one model.** The official pipeline generates samples with
an English speaker-mixing model. Nonno has no English, so a model that only
knows EYE-ris is a model he cannot use. Training runs in three separate stages
and the middle one just globs the positive clip directory, so Italian clips go
in beside the English ones and one model learns both.

**A name that sounds like Iris is the dangerous word.** A Chris or a Doris is
said in the kitchen constantly, by people and by the assistant, and ends in the
same sound. The household's names lead the negatives list below: put yours there.
""")

code("""
# A GPU makes the difference between minutes and hours here.
!nvidia-smi || print("NO GPU — stop and set Runtime > Change runtime type > T4 GPU")
""")

md("## 1 · Environment")

code("""
# piper-sample-generator provides the synthetic speech.
!git clone https://github.com/rhasspy/piper-sample-generator
!wget -q -O piper-sample-generator/models/en_US-libritts_r-medium.pt \\
  'https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt'
!pip install -q piper-phonemize webrtcvad

# openWakeWord itself, with the training extras.
!git clone https://github.com/dscripka/openwakeword
!pip install -q -e ./openwakeword

!pip install -q mutagen==1.47.0 torchinfo==1.8.0 torchmetrics==1.2.0 \\
  speechbrain==0.5.14 audiomentations==0.33.0 torch-audiomentations==0.11.0 \\
  acoustics==0.2.6 tensorflow-cpu==2.8.1 tensorflow_probability==0.16.0 \\
  onnx_tf==1.10.0 pronouncing==0.2.0 datasets==2.14.6 deep-phonemizer==0.0.19
""")

code("""
import os
import subprocess
import sys
from pathlib import Path

import datasets
import numpy as np
import scipy.io.wavfile
import yaml
from tqdm import tqdm
""")

md("## 2 · Background audio, room reverb, and the negative feature sets")

code("""
# Room impulse responses, so the model hears a kitchen rather than a studio.
os.makedirs("mit_rirs", exist_ok=True)
rirs = datasets.load_dataset(
    "davidscripka/MIT_environmental_impulse_responses", split="train", streaming=True)
for row in tqdm(rirs, desc="room reverb"):
    name = row["audio"]["path"].split("/")[-1]
    scipy.io.wavfile.write(f"mit_rirs/{name}", 16000,
                           (row["audio"]["array"] * 32767).astype(np.int16))
""")

code("""
# Background noise. The kitchen has a television in it, so the music set
# matters more here than it would in a quiet room.
os.makedirs("audioset", exist_ok=True)
!wget -q -O audioset/bal_train09.tar \\
  https://huggingface.co/datasets/agkphysics/AudioSet/resolve/main/data/bal_train09.tar
!cd audioset && tar -xf bal_train09.tar

os.makedirs("audioset_16k", exist_ok=True)
clips = datasets.Dataset.from_dict(
    {"audio": [str(p) for p in Path("audioset/audio").glob("**/*.flac")]})
clips = clips.cast_column("audio", datasets.Audio(sampling_rate=16000))
for row in tqdm(clips, desc="noise"):
    name = row["audio"]["path"].split("/")[-1].replace(".flac", ".wav")
    scipy.io.wavfile.write(f"audioset_16k/{name}", 16000,
                           (row["audio"]["array"] * 32767).astype(np.int16))

os.makedirs("fma", exist_ok=True)
music = iter(datasets.load_dataset("rudraml/fma", name="small", split="train", streaming=True)
             .cast_column("audio", datasets.Audio(sampling_rate=16000)))
HOURS = 2  # the kitchen usually has something playing, so more music than the default
for _ in tqdm(range(HOURS * 3600 // 30), desc="music"):
    row = next(music)
    name = row["audio"]["path"].split("/")[-1].replace(".mp3", ".wav")
    scipy.io.wavfile.write(f"fma/{name}", 16000,
                           (row["audio"]["array"] * 32767).astype(np.int16))
""")

code("""
# Pre-computed features: ~2,000 hours of speech as negatives, and ~11 hours
# held back to estimate the false-positive rate. These are large downloads.
!wget -q --show-progress https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main/openwakeword_features_ACAV100M_2000_hrs_16bit.npy
!wget -q --show-progress https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main/validation_set_features.npy
""")

md("## 3 · The configuration")

code('''
config = yaml.safe_load(open("openwakeword/examples/custom_model.yml").read())

config["target_phrase"] = ["iris"]
config["model_name"] = "iris"

# Phrases the model must learn NOT to fire on, on top of the ones it works out
# for itself from phoneme overlap.
config["custom_negative_phrases"] = [
    # The household's names; put yours here. One that ends in the same sound
    # as Iris ("Chris", "Doris") matters most, said many times a day by people
    # and by the assistant. The rest are here because a name spoken across a
    # room is exactly the kind of thing that trips a short wake word.
    "Alex", "Chris", "Doris", "Leo", "Marta", "Rosa", "Bruno", "Nonno",

    # Other assistants, which get said near this one.
    "Alexa", "hey Google", "okay Google", "Siri", "hey Siri",

    # English words that overlap "EYE-ris".
    "virus", "Irish", "iron", "ice", "eyes", "I was", "I rise", "arrives",
    "sirens", "tires", "wires", "hires", "higher", "my wrist", "eye rest",

    # Italian words and names that overlap "EE-ris".
    "Irene", "Irina", "iride", "Idris", "ibis", "riso", "grigi", "birra",
]

# The stock numbers. Raise both if the finished model misses too often; the
# generation step is the slow part and can simply be re-run to top up.
config["n_samples"] = 10000
config["n_samples_val"] = 2000

config["background_paths"] = ["./audioset_16k", "./fma"]
config["false_positive_validation_data_path"] = "validation_set_features.npy"
config["feature_data_files"] = {
    "ACAV100M_sample": "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"}
config["output_dir"] = "./iris_model"

# Left at the 0.2/hour default on purpose, which is tempting to tighten and
# should not be. The selection step keeps only checkpoints under this rate and
# then takes the best recall among them; if nothing clears the bar the list is
# empty and training dies on `max()` of nothing, at the very end, after the
# half hour has already been spent.
#
# False wakes are better fought at runtime anyway: --threshold and
# --trigger-level on the container are free, instant and reversible, and they
# are tuned against this kitchen's actual television rather than against a
# validation set recorded somewhere else. See section 8.
config["target_false_positives_per_hour"] = 0.2

with open("iris.yaml", "w") as handle:
    yaml.dump(config, handle)

print(yaml.dump({k: config[k] for k in
                 ("target_phrase", "model_name", "n_samples",
                  "target_false_positives_per_hour")}))
''')

md("""
## 4 · Positive samples, English

The long step. If it stops early, just run it again — it counts what is already
on disk and tops up to the target.
""")

code("""
!{sys.executable} openwakeword/openwakeword/train.py --training_config iris.yaml --generate_clips
""")

md("""
## 5 · Positive samples, Italian

The step the stock notebook does not have. The generator above mixes English
speaker embeddings, so everything it produced says *EYE-ris*. These are
ordinary Italian Piper voices saying *EE-ris*, written into the same
directories — the augmentation step globs the folder, so it picks them up
without knowing or caring where they came from.

**Piper has three Italian voices and this uses two.** `paola` was dropped
after listening to her output: she renders the Italian tap-*r* as a fricative,
so "Iris" comes out as "eefis", and at other settings she drops the initial
vowel and produces "ise". A mispronounced phoneme is the acoustic model being
wrong, not a setting, and a wake word trained on the wrong word is worse than
useless. `riccardo` is weighted twice `serena` because he is the only male
voice and the people who will say this name in Italian are men.

**Why the text below is `"Iris,"` and not `"Iris"`.** The first batch was
generated as `"Iris."` and came out wrong in a way that is obvious once heard:
120–200 ms of speech for a two-syllable word, with the stress on the *second*
syllable, so it sounded like somebody saying "-ris". Slowing it down did not
help — the Italian voices pad the extra time onto the end as silence instead
of articulating the word. Changing the punctuation did help, and a lot: with a
comma or an exclamation mark the word stretches properly and the stress moves
to the first syllable, which is where it belongs.

That fits what a wake word actually is. Nobody states "Iris." as a flat
sentence; they *address* her. The comma and the exclamation mark give the two
real intonations — calm and called-across-the-room — and the training set
should have both.

This is specific to the Italian voices. The same test in English articulated
the bare word fine, which is why section 4 is left alone.
""")

code('''
# Piper has three Italian voices. Only two are here.
#
# paola was dropped after listening: she renders the Italian tap-r as a
# fricative, so "Iris" comes out "eefis", and on other settings she loses the
# initial vowel and produces "ise". That is the acoustic model mispronouncing
# a phoneme, not a parameter being wrong, so no amount of tuning fixes it —
# and a wake word trained on a mispronunciation is trained on the wrong word.
#
# The weights favour riccardo because he is the only male voice and the people
# who will actually say "Iris" in Italian in this kitchen are men. serena
# keeps a female voice in the set so it does not overfit to one timbre.
VOICES = {"it_IT-riccardo-x_low": 2, "it_IT-serena-medium": 1}
BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/it/it_IT"

# piper-tts loads an ordinary .onnx voice and synthesises from Python, with no
# torch and no subprocess. The openWakeWord setup above does not install it —
# its own generator is a .pt file and never needs it. Installed here rather
# than in section 1 so that it lands after the English clips are safely on
# disk; if the training steps later complain about versions, re-run the pip
# cell in section 1 and carry on from section 7.
!pip install -q piper-tts onnxruntime

VOICE_DIR = os.path.abspath("voices")
os.makedirs(VOICE_DIR, exist_ok=True)
for voice in VOICES:
    speaker, quality = voice.replace("it_IT-", "").rsplit("-", 1)
    for suffix in (".onnx", ".onnx.json"):
        target = f"{VOICE_DIR}/{voice}{suffix}"
        if not os.path.exists(target):
            url = f"{BASE}/{speaker}/{quality}/{voice}{suffix}?download=true"
            subprocess.run(["wget", "-q", "-O", target, url], check=True)
print(sorted(os.listdir(VOICE_DIR)))
''')

code('''
import array
import wave

import scipy.signal
from piper import PiperVoice, SynthesisConfig


def speech_span(pcm, rate):
    """Seconds of actual speech, ignoring the silence Piper pads around it.

    The quality gate below needs this because the failure being guarded
    against produced clips of the right file length and the wrong word
    length — the padding grew while the word stayed clipped.
    """
    hop = max(1, rate // 200)
    env = [float(np.sqrt(np.mean(pcm[i:i + hop].astype(np.float64) ** 2)))
           for i in range(0, len(pcm) - hop, hop)]
    if not env:
        return 0.0
    peak = max(env)
    loud = [i for i, v in enumerate(env) if v > peak * 0.08]
    return (loud[-1] - loud[0]) * hop / rate if loud else 0.0


def say(voice, text, length, noise, shift=1.0):
    """One utterance, as 16 kHz mono int16.

    `shift` moves pitch and formants together, the way a tape played at the
    wrong speed does. That is a crude imitation of a different-sized person
    rather than a real voice conversion, but with only two Italian voices
    available it is the cheapest way to stop the detector learning two
    specific throats. Kept small: past about 8% it stops sounding human.
    """
    cfg = SynthesisConfig(length_scale=length, noise_scale=noise,
                          noise_w_scale=0.9, normalize_audio=True)
    chunks = list(voice.synthesize(text, syn_config=cfg))
    pcm = array.array("h")
    for chunk in chunks:
        pcm.frombytes(chunk.audio_int16_bytes)
    native = np.frombuffer(pcm.tobytes(), dtype=np.int16)
    # Pretending the clip was recorded at a different rate is what performs
    # the shift; resampling to 16k from there is the ordinary conversion.
    rate = int(chunks[0].sample_rate * shift)
    if rate == 16000:
        return native
    # Polyphase, so this is a real resample rather than dropped samples.
    return scipy.signal.resample_poly(native, 16000, rate).astype(np.int16)
''')

code('''
# Both real intonations: addressed calmly, and called across a room. A flat
# "Iris." is deliberately absent — see the note above.
FORMS = ["Iris,", "Iris!"]

# Measured range for these voices. Below 1.1 the word is rushed; above 1.5
# riccardo in particular starts to drawl.
LENGTHS = [1.1, 1.2, 1.3, 1.4, 1.5]
NOISES = [0.5, 0.667, 0.8]

# Stand-ins for different-sized speakers. 1.0 is included so plenty of clips
# are the voice as it really sounds.
SHIFTS = [0.94, 0.97, 1.0, 1.03, 1.06]

# A human says "Iris" in roughly 0.4s. Anything far outside that is the voice
# misfiring rather than a person sounding different, and a training set full
# of those teaches the detector a rhythm nobody speaks.
MIN_SPEECH, MAX_SPEECH = 0.28, 0.75

ITALIAN_SAMPLES = 2500

train_dir = Path("iris_model/iris/positive_train")
test_dir = Path("iris_model/iris/positive_test")
train_dir.mkdir(parents=True, exist_ok=True)
test_dir.mkdir(parents=True, exist_ok=True)
for stale in list(train_dir.glob("it_*.wav")) + list(test_dir.glob("it_*.wav")):
    stale.unlink()

kept = rejected = 0
settings = [(f, l, n, s)
            for f in FORMS for l in LENGTHS for n in NOISES for s in SHIFTS]
share = sum(VOICES.values())

for name, weight in VOICES.items():
    voice = PiperVoice.load(f"{VOICE_DIR}/{name}.onnx")
    wanted = ITALIAN_SAMPLES * weight // share
    for i in tqdm(range(wanted), desc=name.replace("it_IT-", "")):
        form, length, noise, shift = settings[i % len(settings)]
        audio = say(voice, form, length, noise, shift)
        if not MIN_SPEECH <= speech_span(audio, 16000) <= MAX_SPEECH:
            rejected += 1
            continue
        # One in seven held back, and the name must not collide with the
        # English clips, which the official generator numbered 0.wav upwards.
        into = test_dir if kept % 7 == 0 else train_dir
        with wave.open(str(into / f"it_{name}_{i}.wav"), "w") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(audio.tobytes())
        kept += 1

print(f"kept {kept}, rejected {rejected} for length")
print(f"positive_train: {len(list(train_dir.glob('*.wav')))} clips "
      f"({len(list(train_dir.glob('it_*.wav')))} Italian)")
print(f"positive_test:  {len(list(test_dir.glob('*.wav')))} clips "
      f"({len(list(test_dir.glob('it_*.wav')))} Italian)")
''')

md("""
### A listen before committing an hour to it

Worth actually playing these. If the Italian clips do not sound like somebody
saying *Iris*, nothing downstream can fix it.
""")

code('''
from IPython.display import Audio, display

for clip in sorted(train_dir.glob("it_*.wav"))[:3]:
    print(clip.name)
    display(Audio(str(clip)))
for clip in sorted(train_dir.glob("[0-9]*.wav"))[:3]:
    print(clip.name)
    display(Audio(str(clip)))
''')

md("""
## 6 · Italian negatives

The same trick for the other side. `custom_negative_phrases` above is
synthesised with the English generator, so "Irene" and "iride" come out with an
English accent — useful, but not the thing Nonno will actually say near the
microphone.
""")

code('''
ITALIAN_NEGATIVES = [
    "Alex", "Chris", "Doris", "Leo", "Marta", "Bruno", "nonno",
    "Irene", "Irina", "iride", "Idris", "ibis", "riso", "grigi", "birra",
    "il riso", "hai visto", "arrivo", "va bene", "grazie", "buongiorno",
]

neg_train = Path("iris_model/iris/negative_train")
neg_test = Path("iris_model/iris/negative_test")
neg_train.mkdir(parents=True, exist_ok=True)
neg_test.mkdir(parents=True, exist_ok=True)
for stale in list(neg_train.glob("it_*.wav")) + list(neg_test.glob("it_*.wav")):
    stale.unlink()

# No length gate here. A negative that comes out rushed or drawled is still a
# perfectly good example of a sound that is not the wake word, and the point
# of these is coverage rather than realism.
made = 0
names = list(VOICES)
for i, phrase in enumerate(tqdm(ITALIAN_NEGATIVES, desc="negatives")):
    slug = phrase.replace(" ", "_").replace("à", "a")
    voice = PiperVoice.load(f"{VOICE_DIR}/{names[i % len(names)]}.onnx")
    for j, (length, noise) in enumerate(
            [(l, n) for l in (1.0, 1.15, 1.3) for n in (0.5, 0.667, 0.8)] * 7):
        if j >= 60:
            break
        audio = say(voice, phrase + ",", length, noise)
        into = neg_test if made % 7 == 0 else neg_train
        with wave.open(str(into / f"it_{slug}_{j}.wav"), "w") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(audio.tobytes())
        made += 1

print(f"negative_train: {len(list(neg_train.glob('*.wav')))} clips")
print(f"negative_test:  {len(list(neg_test.glob('*.wav')))} clips")
''')

md("## 7 · Augment, then train")

code("""
!{sys.executable} openwakeword/openwakeword/train.py --training_config iris.yaml --augment_clips
""")

code("""
!{sys.executable} openwakeword/openwakeword/train.py --training_config iris.yaml --train_model
""")

md("""
### If the .tflite is missing

Colab sometimes fails the final conversion silently. This redoes it from the
ONNX file, which is always written.
""")

code('''
import glob

if not glob.glob("iris_model/*.tflite"):
    import tempfile

    import onnx
    import tensorflow as tf
    from onnx_tf.backend import prepare

    onnx_path = glob.glob("iris_model/*.onnx")[0]
    with tempfile.TemporaryDirectory() as tmp:
        prepare(onnx.load(onnx_path), device="CPU").export_graph(f"{tmp}/tf_model")
        tflite = tf.lite.TFLiteConverter.from_saved_model(f"{tmp}/tf_model").convert()
    with open("iris_model/iris.tflite", "wb") as handle:
        handle.write(tflite)

print(glob.glob("iris_model/*.tflite"), glob.glob("iris_model/*.onnx"))
''')

code('''
from google.colab import files

model = sorted(glob.glob("iris_model/*.tflite"))[0]
print(f"{model}  ({os.path.getsize(model) // 1024} KiB)")
files.download(model)
''')

md("""
## 8 · Installing it at home

Put `iris.tflite` in `homelab/wyoming-openwakeword/data/`, then in
`homelab/wyoming-openwakeword/docker-compose.yml`:

```yaml
    command: >
      --custom-model-dir /data
      --preload-model alexa
      --preload-model iris
      --threshold 0.5
      --trigger-level 1
```

and in the kitchen voice service, run both names while the household gets used
to the new one:

```
KITCHEN_VOICE_WAKE_WORD="iris,alexa"
```

Then `docker compose up -d` and restart `kitchen-voice.service`.

### Tuning it once it is in

A two-syllable wake word will need this, so expect to come back to it.

- **It fires at the television.** Raise `--trigger-level` to `2` first — it
  requires two detections in a row and costs almost nothing in responsiveness.
  Only then raise `--threshold` toward `0.7`, which starts costing real misses.
- **It misses Nonno but not you.** The Italian half of the training set was too
  small. Re-run section 5 with a larger `ITALIAN_SAMPLES` and retrain.
- **It misses both of you.** Lower `--threshold` to `0.4`, and if that is not
  enough, raise `n_samples` and train again.

`journalctl --user -u kitchen-voice -f | grep "wake word heard"` shows which
name fired and how far behind the detector was running.
""")

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out = Path(__file__).with_name("train_iris_wakeword.ipynb")
out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
print(f"{out}  ({len(cells)} cells)")
