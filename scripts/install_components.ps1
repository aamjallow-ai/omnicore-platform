Param(
    [string[]]$Packages = @('pyttsx3','psutil')
)
Write-Host "Installing OmniCore components"
foreach ($pkg in $Packages) {
    Write-Host "Installing $pkg"
    python -m pip install --use-pep517 $pkg
}
Write-Host "Done"

