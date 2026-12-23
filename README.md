# Speech Segmenter
Created by Wellington Mendes (UFU, 2025) wellington.mendes@ufu.br
(http://www.portal.ileel.ufu.br/pessoas/docentes/wellington-araujo-mendes-junior)

A local Python pipeline for pause-based segmentation of recorded
utterances, automated speech recognition (ASR), and optional identification
of randomized experimental stimuli. Exports Praat TextGrids and CSV tables. The segmentation algorithm was conceptually inspired by Praat's silence-based segmentation functionality and independently implemented in Python. 
Designed for controlled read-speech experiments in phonetics and linguistics. It is not a phonetic forced aligner or a grammatical sentence boundary detector.

# Associated open-source projects

Whisper

Faster Whisper

Silero VAD

CTranslate2

NumPy

SciPy

PySoundFile

Praat

# Academic references

Boersma, P. (2001). Praat, a system for doing phonetics by computer. Glot International, 5(9/10), 341–345.

Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). Robust speech recognition via large-scale weak supervision. Proceedings of the 40th International Conference on Machine Learning, 202, 28492–28518. https://proceedings.mlr.press/v202/radford23a.html

Harris, C. R., et al. (2020). Array programming with NumPy. Nature, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2

Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. Nature Methods, 17, 261–272. https://doi.org/10.1038/s41592-019-0686-2

## Install (Python 3.12, Windows / macOS / Linux)

Clone or extract the repository, then open a terminal in its root.

```sh
python -m venv .venv
```

Activate the environment (Windows PowerShell: ` .\.venv\Scripts\Activate.ps1 `;
macOS/Linux: `source .venv/bin/activate`), then:

```sh
python -m pip install -r requirements.txt
```

For the reference Windows environment, instead install
`requirements-lock-windows.txt` (full observed package versions). The direct
dependencies are pinned in requirements.txt; the full lock is an environment
snapshot, not a cross-platform guarantee. Install Python 3.12.x. CPU mode is
the default. GPU mode requires a compatible CUDA/CTranslate2 installation.

The first transcription run downloads the pinned multilingual Whisper Medium
model from Hugging Face (about 1.5 GB). No API key or paid API is required for
this public model. Audio stays local; model download is the only network use
performed by this pipeline. Use `--offline` once the model is cached.

## Quick start

Create a local `data` directory and put WAV files in it.

**1. Segment by acoustic activity without downloading the Whisper model**

```sh
python segmenter.py data --segment-only --output results/segments
```

**2. Segment and transcribe freely**

```sh
python segmenter.py data --language pt --output results/asr
```

Change pt to another supported language code, e.g. en, or use auto.
The first positional argument accepts a single WAV file or a directory
(nonrecursive; one recording per participant is convenient).

**3. Optionally use neural voice-activity detection**

```sh
python segmenter.py data --detector vad --segment-only --output results/vad
```

This uses the Silero VAD bundled in faster-whisper. The default RMS method
detects acoustic energy (including nonspeech sounds), whereas VAD estimates
speech activity. Both are followed by pause merging and protective padding.
Neither method determines syntactic sentence boundaries.

**4. Optional closed-set stimulus identification**

```sh
python segmenter.py data --language pt --targets examples/structured.tsv --output results/matched
```

Copy the example TSV to a private local location and replace its rows with
your own stimuli. The simplest format (UTF-8, tab-separated) has id and
sentence. See examples/sentences.tsv for arbitrary English sentences.
For controlled designs with a shared frame, the optional target, following and
frame columns select a weighted matching rule. Each of those three fields
must be a single token; all rows must use the same matching scheme.

The program does not require the presentation order and never forces exactly
one assignment per stimulus. Repeated IDs are flagged, not silently removed.
For experimental work, a presentation-order log is a stronger source of
stimulus identity than ASR and should be preferred where available.

## Reference preset

Defaults reproduce the revised RMS segmentation parameters used in the
original controlled-recording workflow. They were calibrated on one pilot
recording, not on a benchmark or a representative sample.

| Parameter | Default | Meaning |
|---|---:|---|
| --detector | rms | RMS activity detection; vad is optional |
| --threshold-db | -26 | Relative to the RMS reference |
| --percentile | 99.5 | Reference percentile of frame RMS |
| --window-ms | 30 | RMS analysis window (ms) |
| --hop-ms | 10 | Frame advance (ms) |
| --min-silence | 0.8 | Bridge gaps shorter than this (s) |
| --min-speech | 0.3 | Flag shorter raw spans (s); do not delete |
| --padding | 0.18 | Extra margin on each side (s, bounded by neighbors) |
| --vad-threshold | 0.5 | Silero threshold, VAD mode only |
| --language | pt | Recognition language or auto |
| --beam-size | 5 | ASR beam size |
| --score | 0.80 | Flag low lexical similarity |
| --margin-score | 0.015 | Flag closely ranked candidates |
| --plausible | 0.55 | Minimum score for a provisional label |

Use `python segmenter.py --help` for all options. If recording levels or
pause structure differ, calibrate on a small representative subset.
A higher (less negative) RMS threshold typically reduces background detections
but may clip low-amplitude speech. A longer minimum silence bridges more
internal pauses but can combine separate utterances.

## Method

Audio is loaded as float32; for multichannel input the channel with the
highest mean squared amplitude is used. The RMS threshold is calculated as
reference RMS times 10^(threshold_dB/20). Adjacent active regions separated
by less than the specified minimum silence are joined. Padding is bounded
by the recording and the midpoint between neighboring regions. Silence
intervals are left blank. Very short regions are retained for review.
The optional VAD runs at 16 kHz, followed by the same merge/pad step.

For ASR, the selected region is resampled to 16 kHz using polyphase
resampling, then decoded independently with faster-whisper (temperature 0,
no preceding-text conditioning, no additional VAD). CPU uses int8 and
CUDA uses float16. No target-list prompting is applied to ASR.

The optional closed-set matcher removes diacritics and punctuation for
comparison but preserves original spelling in output. For arbitrary sentences,
the score is a character sequence similarity ratio. For structured
stimuli it is 0.70 times target similarity + 0.25 times following-word
similarity + 0.05 times exact frame match. It searches up to three
recognized tokens preceding the following word. These heuristic scores
are not calibrated probabilities or measures of acoustic similarity.
All candidate assignments remain provisional. XXX means a short region,
empty recognition, or an implausible match: not a definitive exclusion.
Duplicate, uncertain and incomplete recognitions are explicitly flagged.

## Outputs

Each run creates local files with a suffix (_segments or _annotated):

- TextGrid: speech candidate intervals and intervening silences. Full runs
  provide sentence, transcription_ASR, and review tiers. Without a target
  list, the sentence tier contains the recognized text.
- CSV: time boundaries, raw ASR, provisional label, review flags and two
  ranked candidates/scores where applicable.
- JSON: pipeline and dependency versions, Python/platform, input WAV SHA-256,
  target-list SHA-256, parameter values, channel, model revision, duration
  and counts. Model paths supplied manually have no verified upstream revision.
- _unassigned.csv: target IDs not provisionally assigned, when using a list.

Existing outputs are protected by default; choose a new directory or
explicitly request --overwrite. Open the WAV and TextGrid together in Praat
and audit boundaries and candidate identifications before measurements.

## Reproducibility and tests

The default model is Systran/faster-whisper-medium at immutable revision
08e178d48790749d25932bbc082711ddcfdfbc4f. Use --offline to use the cached
snapshot, or --model-path for an alternative local CTranslate2 model
(the model binary hash is recorded when available). For reproducible
results, preserve the model revision, lock file, input and target hashes,
manifest, review decisions and the released code version. Exact ASR text
may vary across hardware, device, library versions or threading; deterministic
bitwise output is not guaranteed. Use --device cpu and optionally
--cpu-threads 1 to constrain concurrency.

Run synthetic unit and integration tests without the Whisper model:

```sh
python -m unittest discover -s tests -v
```

The synthetic tests check pause merging, silence, matching, TextGrid
coverage, output creation and overwrite protection. They do not measure
ASR accuracy or support claims about VAD sensitivity.

## Limitations and responsible research use

- Energy thresholds are not linguistic segmentation and can capture noise.
- VAD may miss weak speech or fricatives and may mistake other sounds for speech.
- Whisper is biased toward familiar words: similar pseudowords and subtle
  phonetic contrasts can be misrecognized. Never use ASR text to establish
  whether a phonetic process occurred.
- Report acoustic validation, annotation rules, manual correction procedures
  and accuracy against an independent gold-standard sample.
- The original recordings, target stimuli, derived private annotations and
  personal data are not included. Publish such data only under the applicable
  consent, ethics and data-sharing permissions. Keep those files outside the
  repository, e.g. data/ or private/. Check staged files before pushing.

## License

If using the pipeline, cite your released repository version and the
underlying tools:

- Radford et al. (2023), *Robust Speech Recognition via Large-Scale Weak Supervision*:
  https://proceedings.mlr.press/v202/radford23a.html
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- Silero VAD (if selected): https://github.com/snakers4/silero-vad
- Praat: https://www.fon.hum.uva.nl/praat/

Original pipeline code is offered under the MIT license (LICENSE).
Upstream licenses remain applicable; see THIRD_PARTY_NOTICES.md.
