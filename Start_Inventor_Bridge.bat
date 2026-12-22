@echo off
title CadGen Autodesk Inventor Live COM Bridge
cd /d "%~dp0"
echo Starting CadGen Local Autodesk Inventor COM Bridge on http://127.0.0.1:8001 ...
python -m cadgen.server --port 8001
pause
