"""Pause-based speech segmentation, optional ASR and stimulus matching."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import platform
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

VERSION = "1.0.0"
MODEL = "Systran/faster-whisper-medium"
REVISION = "08e178d48790749d25932bbc082711ddcfdfbc4f"
FIELDS = ["segment", "start_s", "end_s", "duration_s", "label", "asr",
          "status", "candidate_1", "candidate_2", "score_1", "score_2", "target_id"]

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def normalize(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return re.findall(r"[^\W_]+", "".join(c for c in s if not unicodedata.combining(c)))

def similarity(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()

def read_targets(path):
    if not path:
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not {"id", "sentence"}.issubset(reader.fieldnames or []):
            raise ValueError("Target TSV requires id and sentence columns.")
        rows = [{k: (v or "").strip() for k, v in row.items() if k} for row in reader]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Target IDs must be nonempty and unique.")
    for r in rows:
        if not r["id"] or not normalize(r["sentence"]):
            raise ValueError("Missing ID or sentence.")
        if any(r.get(k) for k in ("target", "following", "frame")):
            if any(len(normalize(r.get(k, ""))) != 1 for k in ("target", "following", "frame")):
                raise ValueError("Structured matching requires single-token target, following and frame.")
    structured = [bool(r.get("target")) for r in rows]
    if any(structured) and not all(structured):
        raise ValueError("Do not mix structured and full-sentence matching rows.")
    return rows

def rank_candidates(transcript, targets):
    words = normalize(transcript)
    if not words:
        return []
    scores = []
    for t in targets:
        if not t.get("target"):
            score = similarity(" ".join(words), " ".join(normalize(t["sentence"])))
            scores.append((score, score, score, t))
            continue
        target, following, frame = (normalize(t[k])[0] for k in ("target", "following", "frame"))
        best = (0., 0., 0.)
        for k in range(1, len(words)):
            adv = similarity(words[k], following)
            if adv < .65:
                continue
            for n in (1, 2, 3):
                if k < n:
                    continue
                lexical = similarity("".join(words[k-n:k]), target)
                frame_score = float(k > n and words[k-n-1] == frame)
                best = max(best, (.70*lexical + .25*adv + .05*frame_score, lexical, adv))
        scores.append((*best, t))
    return sorted(scores, key=lambda x: x[0], reverse=True)

def classify(transcript, targets, args):
    row = dict(label="XXX", asr=transcript, status="NO_TRANSCRIPT_REVIEW",
               candidate_1="", candidate_2="", score_1="", score_2="", target_id="")
    if not normalize(transcript):
        return row
    if not targets:
        row.update(label=transcript, status="ASR_REVIEW")
        return row
    ranking = rank_candidates(transcript, targets)
    score, lex, ctx, top = ranking[0]
    second = ranking[1] if len(ranking) > 1 else None
    row.update(candidate_1=top["sentence"], candidate_2=second[3]["sentence"] if second else "",
               score_1=round(score, 4), score_2=round(second[0], 4) if second else "",
               target_id=top["id"])
    structured = bool(top.get("target"))
    if score < args.plausible or (structured and (lex < .45 or ctx < .65)):
        row["status"] = "NO_PLAUSIBLE_CANDIDATE_REVIEW"
        return row
    alerts = []
    if score < args.score or (structured and (lex < .75 or ctx < .85)):
        alerts.append("LOW_SIMILARITY")
    if second and score - second[0] < args.margin_score:
        alerts.append("AMBIGUOUS")
    if structured and normalize(transcript).count(normalize(top["frame"])[0]) != 1:
        alerts.append("CHECK_COMPLETENESS_OR_REPETITION")
    row.update(label=top["sentence"], status=" | ".join(alerts) or "PROVISIONAL_REVIEW")
    return row

def merge_and_pad(groups, dur, min_silence, pad, min_speech):
    merged = []
    for a, b in groups:
        if merged and a - merged[-1][1] < min_silence:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    result = []
    for i, (a, b) in enumerate(merged):
        lo = (merged[i-1][1]+a)/2 if i else 0.
        hi = (b+merged[i+1][0])/2 if i+1 < len(merged) else dur
        result.append((max(lo, a-pad), min(hi, b+pad), b-a < min_speech))
    return result

def rms_segments(y, sr, args):
    window = max(1, round(sr*args.window_ms/1000))
    hop = max(1, round(sr*args.hop_ms/1000))
    rms = np.array([np.sqrt(np.mean(y[i:i+window]**2)) for i in range(0,len(y),hop)])
    if not len(rms) or rms.max() < 1e-9:
        return [], None
    ref = max(float(np.percentile(rms, args.percentile)), 1e-9)
    threshold = ref * 10**(args.threshold_db/20)
    # Match the research preset: merge frames, then bridge short gaps.
    groups = []
    start = None
    for i, active in enumerate(rms >= threshold):
        if active and start is None:
            start = i
        elif not active and start is not None:
            groups.append((start*hop/sr, min(len(y)/sr, ((i-1)*hop+window)/sr)))
            start = None
    if start is not None:
        groups.append((start*hop/sr, len(y)/sr))
    return merge_and_pad(groups, len(y)/sr, args.min_silence, args.padding, args.min_speech), threshold

def to_16k(y, sr):
    if sr == 16000:
        return y.astype(np.float32, copy=False)
    g = gcd(sr, 16000)
    return resample_poly(y, 16000//g, sr//g).astype(np.float32)

def vad_segments(y, sr, args):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    y16 = to_16k(y, sr)
    opts = VadOptions(threshold=args.vad_threshold, min_speech_duration_ms=0,
                      min_silence_duration_ms=round(args.min_silence*1000), speech_pad_ms=0)
    chunks = get_speech_timestamps(y16, opts, sampling_rate=16000)
    dur = len(y)/sr
    groups = [(c["start"]/16000, min(dur, c["end"]/16000)) for c in chunks
              if c["start"]/16000 < dur]
    return merge_and_pad(groups, dur, args.min_silence, args.padding, args.min_speech), None

def quote(s):
    return '"' + str(s).replace('"','""').replace("\n"," ").replace("\r"," ") + '"'

def write_textgrid(path, rows, duration, segmentation_only=False):
    tiers = [("segmentation", "label")] if segmentation_only else [
        ("sentence", "label"), ("transcription_ASR", "asr"), ("review", "status")]
    output = ['File type = "ooTextFile"', 'Object class = "TextGrid"', '',
              'xmin = 0', f'xmax = {duration:.9f}', 'tiers? <exists>',
              f'size = {len(tiers)}', 'item []:']
    for j, (name, key) in enumerate(tiers, 1):
        intervals, cursor = [], 0.
        for r in rows:
            a,b = r["start_s"],r["end_s"]
            if a > cursor:
                intervals.append((cursor,a,""))
            intervals.append((a,b,r.get(key,"")))
            cursor=b
        if cursor < duration:
            intervals.append((cursor,duration,""))
        output += [f'    item [{j}]:','        class = "IntervalTier"',
                   f'        name = {quote(name)}','        xmin = 0',
                   f'        xmax = {duration:.9f}', f'        intervals: size = {len(intervals)}']
        for k,(a,b,label) in enumerate(intervals,1):
            output += [f'        intervals [{k}]:',f'            xmin = {a:.9f}',
                       f'            xmax = {b:.9f}',f'            text = {quote(label)}']
    path.write_text("\n".join(output)+"\n", encoding="utf-8-sig")

def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def versions():
    packages = ("numpy","scipy","soundfile","faster-whisper","ctranslate2","onnxruntime","huggingface-hub","av","tokenizers")
    return {p: md.version(p) for p in packages}

def process(wav, args, targets, model):
    suffix = "_segments" if args.segment_only else "_annotated"
    base = args.output / (wav.stem + suffix)
    tg, table, manifest = (Path(str(base)+ext) for ext in (".TextGrid",".csv",".json"))
    missing = Path(str(base)+"_unassigned.csv")
    paths = [tg, table, manifest] + ([missing] if targets and not args.segment_only else [])
    if not args.overwrite and any(p.exists() for p in paths):
        raise FileExistsError("Output exists; use a new output directory or --overwrite.")
    audio,sr=sf.read(wav,dtype="float32",always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Empty or non-finite audio.")
    channel = int(np.argmax(np.mean(audio**2,axis=0)))
    y=audio[:,channel]
    dur=len(y)/sr
    segments,threshold=(rms_segments if args.detector=="rms" else vad_segments)(y,sr,args)
    print(f"{wav.name}: {len(segments)} candidate segments; duration {dur:.2f}s",flush=True)
    rows=[]
    for i,(a,b,short) in enumerate(segments,1):
        row=dict(segment=i,start_s=a,end_s=b,duration_s=b-a,label="XXX",asr="",
                 status="SHORT_REVIEW" if short else "ACTIVITY_REVIEW",
                 candidate_1="",candidate_2="",score_1="",score_2="",target_id="")
        if args.segment_only:
            row["label"]="XXX" if short else "*"
        elif not short:
            clip=to_16k(y[round(a*sr):round(b*sr)],sr)
            decoded,_=model.transcribe(clip,language=None if args.language=="auto" else args.language,
                 beam_size=args.beam_size,temperature=0,condition_on_previous_text=False,vad_filter=False)
            transcript=" ".join(s.text.strip() for s in decoded).strip()
            row.update(classify(transcript,targets,args))
        rows.append(row)
        print(f"  {i:03d}/{len(segments):03d} {a:.2f}-{b:.2f} {row['label']} [{row['status']}]",flush=True)
    assigned=Counter(r["target_id"] for r in rows if r["label"]!="XXX" and r["target_id"])
    for r in rows:
        if r["label"]!="XXX" and assigned[r["target_id"]]>1:
            r["status"]+=" | DUPLICATE_REVIEW"
    args.output.mkdir(parents=True,exist_ok=True)
    write_textgrid(tg,rows,dur,args.segment_only)
    write_csv(table,rows,FIELDS)
    if targets and not args.segment_only:
        write_csv(missing,[{"id":t["id"],"sentence":t["sentence"]} for t in targets if t["id"] not in assigned],["id","sentence"])
    metadata={
        "pipeline_version":VERSION, "script_sha256":sha256(Path(__file__)),
        "python":platform.python_version(),"platform":platform.platform(),
        "packages":versions(),"input_file":wav.name,"input_sha256":sha256(wav),
        "targets_sha256":sha256(args.targets) if args.targets else None,
        "duration_s":dur,"sample_rate_hz":sr,"selected_channel_zero_based":channel,
        "effective_rms_threshold":threshold,"segment_count":len(rows),
        "xxx_count":sum(r["label"]=="XXX" for r in rows),
        "settings":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
                    if k not in ("input","output","targets","model_path")},
        "model_source":None if args.segment_only else (
          {"local_path":args.model_path.name,"verified_revision":None,
           "model_bin_sha256":sha256(args.model_path/"model.bin") if (args.model_path/"model.bin").is_file() else None}
          if args.model_path else {"repo_id":MODEL,"revision":REVISION}),
        "model_compute_type":None if args.segment_only else ("int8" if args.device=="cpu" else "float16"),
    }
    manifest.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"  Saved {tg.name}; review required.",flush=True)

def make_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,help="WAV file or directory of WAV files.")
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--targets",type=Path,help="Optional UTF-8 TSV: id and sentence.")
    p.add_argument("--segment-only",action="store_true")
    p.add_argument("--detector",choices=["rms","vad"],default="rms")
    p.add_argument("--threshold-db",type=float,default=-26)
    p.add_argument("--percentile",type=float,default=99.5)
    p.add_argument("--window-ms",type=float,default=30)
    p.add_argument("--hop-ms",type=float,default=10)
    p.add_argument("--min-silence",type=float,default=.8)
    p.add_argument("--min-speech",type=float,default=.3)
    p.add_argument("--padding",type=float,default=.18)
    p.add_argument("--vad-threshold",type=float,default=.5)
    p.add_argument("--language",default="pt",help="ISO language code or auto.")
    p.add_argument("--score",type=float,default=.80)
    p.add_argument("--margin-score",type=float,default=.015)
    p.add_argument("--plausible",type=float,default=.55)
    p.add_argument("--beam-size",type=int,default=5)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--cpu-threads",type=int,default=0)
    p.add_argument("--model-path",type=Path,help="Optional local CTranslate2 model directory.")
    p.add_argument("--offline",action="store_true",help="Use cached model only.")
    p.add_argument("--overwrite",action="store_true")
    return p

def main():
    p=make_parser()
    a=p.parse_args()
    if not (-100<a.threshold_db<0 and 0<a.percentile<=100 and 0<a.hop_ms<=a.window_ms
            and a.min_silence>0 and a.min_speech>=0 and a.padding>=0
            and 0<a.vad_threshold<1 and 0<=a.plausible<=a.score<=1
            and 0<=a.margin_score<=1 and a.beam_size>0 and a.cpu_threads>=0):
        p.error("Invalid parameter values.")
    files=sorted(f for f in a.input.iterdir() if f.is_file() and f.suffix.lower()==".wav") if a.input.is_dir() else [a.input]
    files=[f for f in files if f.is_file() and f.suffix.lower()==".wav"]
    if not files:
        p.error("No WAV files found.")
    targets=read_targets(a.targets)
    model=None
    if not a.segment_only:
        from faster_whisper import WhisperModel
        model=WhisperModel(str(a.model_path) if a.model_path else MODEL,
                           revision=None if a.model_path else REVISION,
                           local_files_only=a.offline,device=a.device,
                           compute_type="int8" if a.device=="cpu" else "float16",
                           cpu_threads=a.cpu_threads,num_workers=1)
    errors=0
    for f in files:
        try:
            process(f,a,targets,model)
        except Exception as exc:
            print(f"ERROR {f.name}: {exc}",flush=True)
            errors+=1
    if errors:
        raise SystemExit(1)

if __name__=="__main__":
    main()
