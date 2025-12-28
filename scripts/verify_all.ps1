$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
Push-Location $root

function Assert-LastExitCode {
  if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
  }
}

try {
  Write-Host "[1/4] Lint (flake8)" 
  python -m flake8
  Assert-LastExitCode

  Write-Host "[2/4] Unit tests (unittest)" 
  python -m unittest discover -s "$root\tests" -p "test_*.py" -v
  Assert-LastExitCode

  Write-Host "[3/4] Indexing + search smoke" 
  python -m unittest -v "$root\tests\test_indexing_search.py"
  Assert-LastExitCode

  Write-Host "[4/4] Health check" 
  python "$root\scripts\health_check.py"
  Assert-LastExitCode

  Write-Host "verify_all: OK"
  exit 0
} finally {
  Pop-Location
}
