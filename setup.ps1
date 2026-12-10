# WhisperX (lietuvių k.) diegimas Windows kompiuteryje su NVIDIA GPU.
# Paleisti: powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

winget install --id Python.Python.3.11 -e --scope user --accept-package-agreements --accept-source-agreements --silent
winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements --silent

$py = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
& $py -m venv "$here\.venv"
$v = "$here\.venv\Scripts\python.exe"
& $v -m pip install --upgrade pip
& $v -m pip install -r "$here\requirements.txt"
# CUDA PyTorch (pip iš PyPI Windows'ui įdiegia CPU versiją)
& $v -m pip install --force-reinstall --no-deps torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
& $v -c "import torch; print('CUDA:', torch.cuda.is_available())"
