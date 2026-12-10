"""Pokalbio (interviu) transkribavimas su kalbėtojų atskyrimu be HuggingFace žetono.

Kalbėtojai atskiriami pagal balso „atspaudus“ (viešas modelis pyannote/wespeaker-voxceleb-resnet34-LM),
tada kiekviena replika transkribuojama atskirai su faster-whisper large-v3 ir žodynu (zodynas.txt).

Naudojimas:
    python interviu.py <garso_failas> [--speakers 2] [--out APLANKAS]
Rezultatas: <vardas>_replikos.json, .txt ir .srt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SR = 16000


def fmt(sec, srt=False):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}" if srt else f"{h:02d}:{m:02d}:{s:02d}"


def vad_regions(audio):
    hub = Path(torch.hub.get_dir()) / "snakers4_silero-vad_master"
    model, utils = torch.hub.load(str(hub), "silero_vad", source="local", trust_repo=True)
    get_ts = utils[0]
    ts = get_ts(torch.from_numpy(audio), model, sampling_rate=SR,
                min_silence_duration_ms=250, speech_pad_ms=60, min_speech_duration_ms=200)
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def embed_windows(audio, regions, device, win=1.5, step=0.75):
    from pyannote.audio import Inference, Model
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inf = Inference(model, window="whole", device=torch.device(device))
    wins, embs = [], []
    for ri, (s, e) in enumerate(regions):
        if e - s < 0.4:
            continue
        starts = [s] if e - s <= win else list(np.arange(s, e - win + 1e-6, step))
        for ws in starts:
            we = min(ws + win, e)
            chunk = torch.from_numpy(audio[int(ws * SR):int(we * SR)]).unsqueeze(0)
            emb = inf({"waveform": chunk, "sample_rate": SR})
            wins.append((ri, ws, we))
            embs.append(np.asarray(emb).reshape(-1))
    return wins, np.stack(embs)


def cluster(embs, k):
    """Spectral clustering on cosine affinity; robust to outlier windows (laughter, noise)."""
    from sklearn.cluster import SpectralClustering
    x = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    aff = np.clip(x @ x.T, 0, 1)
    labels = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=0).fit_predict(aff)
    print("Kalbėtojų langų skaičius:", np.bincount(labels).tolist())
    return labels


def build_turns(regions, wins, labels, gap=1.0):
    # label each region piece by window labels (median-smoothed within region)
    pieces = []
    by_region = {}
    for (ri, ws, we), lab in zip(wins, labels):
        by_region.setdefault(ri, []).append((ws, we, int(lab)))
    for ri, (s, e) in enumerate(regions):
        ws = by_region.get(ri)
        if not ws:
            # too short: inherit previous label later
            pieces.append([s, e, None])
            continue
        labs = [w[2] for w in ws]
        if len(labs) >= 3:
            labs = [sorted(labs[max(0, i - 1):i + 2])[len(labs[max(0, i - 1):i + 2]) // 2] for i in range(len(labs))]
        cur_s, cur_l = s, labs[0]
        for (w_s, w_e, _), l in zip(ws, labs):
            if l != cur_l:
                cut = w_s + 0.375  # mid of overlap
                pieces.append([cur_s, cut, cur_l])
                cur_s, cur_l = cut, l
        pieces.append([cur_s, e, cur_l])
    for i, p in enumerate(pieces):
        if p[2] is None:
            p[2] = pieces[i - 1][2] if i else (pieces[i + 1][2] if len(pieces) > 1 else 0)
    turns = []
    for s, e, l in pieces:
        if turns and turns[-1]["spk"] == l and s - turns[-1]["end"] <= gap:
            turns[-1]["end"] = e
        else:
            turns.append({"start": s, "end": e, "spk": l})
    # absorb tiny turns (<0.6 s) into neighbours: likely misclassified
    merged = []
    for t in turns:
        if merged and t["end"] - t["start"] < 0.6:
            merged[-1]["end"] = t["end"]
        elif merged and merged[-1]["spk"] == t["spk"]:
            merged[-1]["end"] = t["end"]
        else:
            merged.append(t)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--speakers", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--only-turns", action="store_true", help="Tik parodyti replikų ribas (be transkribavimo)")
    args = ap.parse_args()
    src = Path(args.audio)
    out_dir = Path(args.out) if args.out else src.parent / "Transkripcijos"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / (src.stem + "_replikos")

    import whisperx
    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio = whisperx.load_audio(str(src))
    print(f"Trukmė {fmt(len(audio) / SR)}")

    cache = base.parent / (src.stem + "_atspaudai.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        regions, wins, embs = [tuple(r) for r in z["regions"]], [tuple(w) for w in z["wins"]], z["embs"]
        wins = [(int(a), b, c) for a, b, c in wins]
    else:
        regions = vad_regions(audio)
        wins, embs = embed_windows(audio, regions, device)
        np.savez(cache, regions=np.array(regions), wins=np.array(wins), embs=embs)
    print(f"Kalbos atkarpų: {len(regions)}, langų: {len(wins)}")
    if args.only_turns:
        labels = cluster(embs, args.speakers)
        turns = build_turns(regions, wins, labels)
        print(f"Replikų: {len(turns)}")
        for t in turns[:40]:
            print(f"  {fmt(t['start'])}-{fmt(t['end'])} K{t['spk'] + 1}")
        return
    labels = cluster(embs, args.speakers)
    turns = build_turns(regions, wins, labels)
    print(f"Replikų: {len(turns)}")

    from faster_whisper import WhisperModel
    words = []
    pf = HERE / "zodynas.txt"
    if pf.exists():
        words = [w.strip() for w in pf.read_text(encoding="utf-8").splitlines() if w.strip() and not w.startswith("#")]
    prompt = ", ".join(words) + "." if words else None
    asr = WhisperModel("large-v3", device=device, compute_type="float16" if device == "cuda" else "int8")
    for i, t in enumerate(turns):
        chunk = audio[int(t["start"] * SR):int(t["end"] * SR)]
        segs, _ = asr.transcribe(chunk, language="lt", beam_size=5, initial_prompt=prompt,
                                 condition_on_previous_text=False, vad_filter=False)
        t["text"] = " ".join(s.text.strip() for s in segs).strip()
        if i % 50 == 0:
            print(f"  {i}/{len(turns)}")

    turns = [t for t in turns if t["text"]]
    json.dump(turns, open(base.with_suffix(".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(base.with_suffix(".txt"), "w", encoding="utf-8") as f:
        for t in turns:
            f.write(f"[{fmt(t['start'])}] KALBĖTOJAS_{t['spk'] + 1}: {t['text']}\n")
    with open(base.with_suffix(".srt"), "w", encoding="utf-8") as f:
        for i, t in enumerate(turns, 1):
            f.write(f"{i}\n{fmt(t['start'], True)} --> {fmt(t['end'], True)}\nKALBĖTOJAS_{t['spk'] + 1}: {t['text']}\n\n")
    print(f"Atlikta -> {base.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
