Write-Host "Setting up OmniCore scheduled tasks..."
try {
  schtasks /Create /SC DAILY /TN OmniCore_Global_Integration /TR "python d:\OmniCore\integration\global_manager.py" /ST 01:30 /F
  Write-Host "Created task OmniCore_Global_Integration"
} catch { Write-Warning "Failed to create OmniCore_Global_Integration: $_" }

try {
  schtasks /Create /SC MINUTE /MO 15 /TN OmniCore_Brains_Monitor /TR "python d:\OmniCore\brains\gateway.py monitor" /F
  Write-Host "Created task OmniCore_Brains_Monitor"
} catch { Write-Warning "Failed to create OmniCore_Brains_Monitor: $_" }

try {
  $cmd = "python -c \"from OmniCore.admin_platform.search_infra import SearchEngine; SearchEngine().index_path('D:/')\""
  schtasks /Create /SC HOURLY /TN OmniCore_Code_Indexer /TR $cmd /F
  Write-Host "Created task OmniCore_Code_Indexer"
} catch { Write-Warning "Failed to create OmniCore_Code_Indexer: $_" }

Write-Host "Scheduler setup complete."
