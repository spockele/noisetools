@echo off

python -m venv .\.venv\

.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools
.\.venv\Scripts\python.exe -m pip install .\noisetools-0.2.1.dev2-py3-none-any.whl
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
