$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python make_icon.py
$ver = (python -c "import ai_station; print(ai_station.__version__)").Trim()
Write-Host "Building AI Station $ver (Windows x64)..."

pyinstaller `
  --noconfirm `
  --clean `
  --onefile `
  --noconsole `
  --name "AI-Station" `
  --icon "packaging\ai-station.ico" `
  --add-data "ai_station\dashboard.html;ai_station" `
  --add-data "ai_station\setup-lan.ps1;ai_station" `
  --add-data "ai_station\templates\gemma4-canonical-2026-07-09.jinja;ai_station\templates" `
  --add-data "ai_station\engines\basalt_runner.py;ai_station\engines" `
  --add-data "ai_station\engines\q27_runner.py;ai_station\engines" `
  run-station.py

Write-Host "Done: dist\AI-Station.exe"
