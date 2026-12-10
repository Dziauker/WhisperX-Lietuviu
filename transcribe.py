"""WhisperX transkribavimas lietuvių kalbai.

Naudojimas:
    python transcribe.py <failas_ar_aplankas> [...] [--out APLANKAS] [--model large-v3]
                         [--diarize] [--speakers N] [--force]

Kiekvienam garso failui sukuria .txt (su laiko žymėmis) ir .srt.
Jau transkribuoti failai praleidžiami (nebent --force).
Kalbėtojų atskyrimui (--diarize) reikia HF_TOKEN aplinkos kintamojo arba .hf_token failo.
"""
import argparse
import gc
import os
import sys
import time
from pathlib import Path

AUDIO_EXT = {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".mkv", ".webm", ".mov"}
HERE = Path(__file__).resolve().parent


def fmt_ts(sec: float, srt: bool = False) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}" if srt else f"{h:02d}:{m:02d}:{s:02d}"


def collect(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXT)
        elif p.is_file() and p.suffix.lower() in AUDIO_EXT:
            files.append(p)
        else:
            print(f"Praleidžiama (ne garso failas): {p}")
    return files


def hf_token():
    tok = os.environ.get("HF_TOKEN")
    f = HERE / ".hf_token"
    if not tok and f.exists():
        tok = f.read_text(encoding="utf-8").strip()
    return tok


def write_outputs(segments, base: Path):
    lines, srt = [], []
    prev_spk = None
    for i, seg in enumerate(segments, 1):
        text = seg["text"].strip()
        spk = seg.get("speaker")
        prefix = f"[{fmt_ts(seg['start'])}] "
        if spk and spk != prev_spk:
            lines.append("")
            prefix += f"{spk}: "
        prev_spk = spk
        lines.append(prefix + text)
        srt.append(f"{i}\n{fmt_ts(seg['start'], True)} --> {fmt_ts(seg['end'], True)}\n"
                   + (f"{spk}: " if spk else "") + text + "\n")
    base.with_suffix(".txt").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    base.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="WhisperX transkribavimas (lietuvių k.)")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", help="Išvesties aplankas (numatyta: 'Transkripcijos' šalia garso failo)")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--language", default="lt")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--diarize", action="store_true", help="Atskirti kalbėtojus (reikia HF_TOKEN)")
    ap.add_argument("--speakers", type=int, help="Tikslus kalbėtojų skaičius (jei žinomas)")
    ap.add_argument("--force", action="store_true", help="Perrašyti jau esamas transkripcijas")
    ap.add_argument("--prompt-file", default=str(HERE / "zodynas.txt"),
                    help="Vardų ir sąvokų žodynas atpažinimui pagerinti (numatyta: zodynas.txt)")
    ap.add_argument("--beam-size", type=int, default=5)
    args = ap.parse_args()

    files = collect(args.inputs)
    if not files:
        sys.exit("Nerasta garso failų.")

    jobs = []
    for f in files:
        out_dir = Path(args.out) if args.out else f.parent / "Transkripcijos"
        base = out_dir / f.stem
        if base.with_suffix(".txt").exists() and not args.force:
            print(f"Jau yra, praleidžiama: {f.name}")
            continue
        jobs.append((f, base))
    if not jobs:
        print("Viskas jau transkribuota.")
        return

    import torch
    import whisperx

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute = args.compute_type if device == "cuda" else "int8"
    print(f"Įrenginys: {device}, modelis: {args.model}, failų: {len(jobs)}")

    asr_options = {"beam_size": args.beam_size, "condition_on_previous_text": False}
    pf = Path(args.prompt_file)
    if pf.exists():
        words = [w.strip() for w in pf.read_text(encoding="utf-8").splitlines()
                 if w.strip() and not w.startswith("#")]
        if words:
            asr_options["initial_prompt"] = ", ".join(words) + "."
            print(f"Žodynas: {len(words)} įrašų iš {pf.name}")
    model = whisperx.load_model(args.model, device, compute_type=compute, language=args.language,
                                vad_method="silero", asr_options=asr_options)
    diarizer = None
    if args.diarize:
        tok = hf_token()
        if not tok:
            sys.exit("Kalbėtojų atskyrimui reikia HF_TOKEN (aplinkos kintamasis arba .hf_token failas).")
        from whisperx.diarize import DiarizationPipeline, assign_word_speakers
        diarizer = DiarizationPipeline(token=tok, device=device)

    for n, (f, base) in enumerate(jobs, 1):
        t0 = time.time()
        print(f"\n[{n}/{len(jobs)}] {f.name}")
        audio = whisperx.load_audio(str(f))
        result = model.transcribe(audio, batch_size=args.batch_size, language=args.language)
        if diarizer is not None:
            dia = diarizer(audio, num_speakers=args.speakers)
            result = assign_word_speakers(dia, result)
        base.parent.mkdir(parents=True, exist_ok=True)
        write_outputs(result["segments"], base)
        dur = len(audio) / 16000
        print(f"  Atlikta per {time.time() - t0:.0f} s (įrašas {fmt_ts(dur)}) -> {base.with_suffix('.txt')}")
        del audio, result
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
