@echo off

python -m venv .\.venv\

.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
