# Run from Windows PowerShell. Installs Ubuntu if needed, without rebooting Windows.
[CmdletBinding()]
param(
    [switch]$Start,
    [ValidatePattern('^(main|[0-9a-fA-F]{40})$')]
    [string]$SourceRevision = 'main',
    [ValidatePattern('^docker\.io/latencylabsai/glm-5\.3-flash-lala-windows@sha256:[0-9a-f]{64}$', Options = [System.Text.RegularExpressions.RegexOptions]::None)]
    [string]$RuntimeImage
)

$ErrorActionPreference = 'Stop'
$distro = 'Ubuntu-24.04'
if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'Arm64') {
    throw 'This setup targets Windows 11 on Arm with NVIDIA RTX Spark.'
}

function Test-UbuntuInstalled {
    $listing = (@(wsl.exe --list --quiet) -join "`n").Replace([string][char]0, '')
    ($LASTEXITCODE -eq 0) -and ($listing -match "(?m)^\s*$distro\s*$")
}

if (-not (Test-UbuntuInstalled)) {
    wsl.exe --install --distribution $distro --web-download --no-launch
    if (-not (Test-UbuntuInstalled)) {
        throw 'Ubuntu is still unavailable. Run this from Administrator PowerShell, restart Windows if WSL requests it, and rerun the same command.'
    }
}

$scriptFile = Join-Path $PSScriptRoot 'setup-windows-wsl.sh'
$downloadDir = $null
$powerRequest = $null
try {
    if (-not (Test-Path -LiteralPath $scriptFile)) {
        $downloadDir = Join-Path ([IO.Path]::GetTempPath()) ('glm-lala-' + [guid]::NewGuid())
        New-Item -Path $downloadDir -ItemType Directory | Out-Null
        $archive = Join-Path $downloadDir 'release.zip'
        Invoke-WebRequest -UseBasicParsing -OutFile $archive -Uri `
            "https://github.com/latencylabsai/GLM-5.3-Flash-lala/archive/$SourceRevision.zip"
        Expand-Archive -LiteralPath $archive -DestinationPath $downloadDir
        $release = Join-Path $downloadDir "GLM-5.3-Flash-lala-$SourceRevision"
        $scriptFile = Join-Path $release 'scripts\setup-windows-wsl.sh'
        if (-not (Test-Path -LiteralPath $scriptFile)) {
            throw 'The release archive does not contain the Windows installer.'
        }
    }
    $linuxScript = wsl.exe -d $distro -u root --exec wslpath -u $scriptFile
    if ($LASTEXITCODE -ne 0) {
        throw 'Ubuntu could not start. Finish WSL setup or restart Windows if requested, then rerun.'
    }
    $setupArgs = @()
    if ($Start) {
        $setupArgs += '--start'
        try {
            . (Join-Path (Split-Path -Parent $scriptFile) 'windows-keep-awake.ps1')
            $powerRequest = [LalaSystemPowerRequest]::Open()
        } catch {
            Write-Warning "Couldn't request that Windows stay awake while Lala is running. $_"
        }
    }
    if ($RuntimeImage) { $setupArgs += @('--runtime-image', $RuntimeImage) }
    wsl.exe -d $distro -u root --exec bash $linuxScript @setupArgs
    $setupExit = $LASTEXITCODE
} finally {
    if ($null -ne $powerRequest) {
        [LalaSystemPowerRequest]::Close($powerRequest)
    }
    if ($null -ne $downloadDir) {
        Remove-Item -LiteralPath $downloadDir -Recurse -Force
    }
}
exit $setupExit
