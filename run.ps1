# Start CubeApp on http://localhost:8000 (also reachable from your phone on the same Wi-Fi).
$backend = Join-Path $PSScriptRoot 'backend'
Set-Location $backend
if (-not (Test-Path '.venv')) {
    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload --reload-dir app
