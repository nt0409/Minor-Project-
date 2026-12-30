@echo off
rem Double-click to start the demo. Open http://127.0.0.1:7860 in a browser when "Running on local URL" appears.
cd /d "%~dp0"
echo Loading the three models, this takes about a minute...
"venv\Scripts\python.exe" app\demo.py --models bert_plain bert_rationale_lam1 bert_rationale_lam1+quantum_s1
pause
