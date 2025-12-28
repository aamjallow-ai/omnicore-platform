param(
  [int]$IntervalSec = 300,
  [string]$StopFile = "D:\OmniCore\logs\stop_verify_watch"
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$logsDir = Join-Path $root 'logs'
$verifyScript = Join-Path $PSScriptRoot 'verify_all.ps1'
$logPath = Join-Path $logsDir 'verify_watch.log'

New-Item -ItemType Directory -Force -Path $logsDir | Out-Null

while ($true) {
  if (Test-Path -LiteralPath $StopFile) {
    try {
      Remove-Item -LiteralPath $StopFile -Force
    } catch {
    }
    Add-Content -LiteralPath $logPath -Value "[$(Get-Date -Format o)] stop file detected; exiting"
    exit 0
  }

  Add-Content -LiteralPath $logPath -Value "[$(Get-Date -Format o)] verify start"

  try {
    $p = Start-Process -FilePath "powershell" -ArgumentList @(
      '-ExecutionPolicy',
      'Bypass',
      '-File',
      $verifyScript
    ) -NoNewWindow -PassThru -Wait

    Add-Content -LiteralPath $logPath -Value "[$(Get-Date -Format o)] verify exit_code=$($p.ExitCode)"
  } catch {
    Add-Content -LiteralPath $logPath -Value "[$(Get-Date -Format o)] verify exception=$($_.Exception.Message)"
  }

  Start-Sleep -Seconds $IntervalSec
}

