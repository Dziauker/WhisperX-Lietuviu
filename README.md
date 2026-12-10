# WhisperX lietuviškai

Garso įrašų transkribavimas lietuvių kalba su [WhisperX](https://github.com/m-bain/whisperX) (modelis `large-v3`, NVIDIA GPU).

## Diegimas (Windows)

```powershell
git clone https://github.com/Dziauker/WhisperX-Lietuviu.git
cd WhisperX-Lietuviu
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Pirmą kartą paleidus atsisiunčiamas ~3 GB modelis.

## Naudojimas

- **Paprasčiausia:** nutempkite garso failus (ar aplanką) ant `transkribuoti.bat`.
- Komandinėje eilutėje:

```powershell
.\.venv\Scripts\python.exe transcribe.py "D:\Irasai" --out "D:\Irasai\Transkripcijos"
```

Kiekvienam įrašui sukuriami `.txt` (su laiko žymėmis) ir `.srt` failai aplanke `Transkripcijos`.
Jau transkribuoti failai praleidžiami (`--force` – perrašyti).

### Kalbėtojų atskyrimas (nebūtina)

1. Susikurkite žetoną https://huggingface.co/settings/tokens ir priimkite sąlygas
   https://huggingface.co/pyannote/speaker-diarization-community-1
2. Įrašykite žetoną į failą `.hf_token` šiame aplanke (arba `HF_TOKEN` aplinkos kintamąjį).
3. Paleiskite su `--diarize` (pasirinktinai `--speakers 2`).

### Interviu be žetono (`interviu.py`)

Dviejų žmonių pokalbiui kalbėtojus galima atskirti ir be Hugging Face žetono:
balsai atpažįstami viešu `wespeaker` modeliu, o kiekviena replika transkribuojama atskirai.

```powershell
.\.venv\Scripts\python.exe interviu.py "D:\Irasai\Interviu.m4a" --out "D:\Irasai\Transkripcijos"
```

Sukuriami `<pavadinimas>_replikos.txt` (`[vv:mm:ss] KALBĖTOJAS_N: tekstas`), `.srt` ir `.json`.
`--only-turns` tik parodo replikų ribas (greitas patikrinimas be transkribavimo).

### Žodynas (`zodynas.txt`)

Vardai, vietovės ir terminai, po vieną eilutėje (`#` – komentaras). Jie perduodami modeliui kaip
užuomina, todėl dažniau atpažįstami teisingai. Naudoja ir `transcribe.py`, ir `interviu.py`.
Failas į git nekeliamas (jame tikri vardai) – pradžiai nukopijuokite `zodynas.pvz.txt` į `zodynas.txt`.

## Pastabos

- RTX 3070 (8 GB): ~1 min. darbo 12 min. įrašui. Trūkstant atminties – `--batch-size 4`.
- Lietuvių kalbai WhisperX neturi žodžių lygiavimo modelio, todėl laiko žymės yra segmentų lygio.
