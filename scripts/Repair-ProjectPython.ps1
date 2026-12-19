param(
    [Parameter(Mandatory)]
    [ValidateSet('app','glove','ml')]
    [string]$Target
)

# Restore a missing versioned Windows runtime without reinstalling site-packages.
$ErrorActionPreference = 'Stop'
$folders = @{app = '.venv'; glove = '.local\board-tools'; ml = '.local\ml-venv'}
$folder = Join-Path (Split-Path -Parent $PSScriptRoot) $folders[$Target]
$cfg = Join-Path $folder 'pyvenv.cfg'
$launcher = Join-Path $folder 'Scripts\python.exe'
$original = [IO.File]::ReadAllText($cfg)
$oldHome = [regex]::Match($original, '(?m)^home = ([^\r\n]+)').Groups[1].Value
$stableRoot = Join-Path $env:LOCALAPPDATA 'GestureVocalizer\Python'
$stablePattern = '^' + [regex]::Escape($stableRoot) + '\\3\.12\.\d+-x64$'
if (($oldHome -notmatch '\\WindowsApps\\OpenAI\.CodexPrimaryRuntime\.[^\\]+_x64__3k8sg7r9htsxt\\dependencies\\python$' -and
     $oldHome -notmatch $stablePattern) -or
    $original -notmatch '(?m)^version = 3\.12\.\d+\s*$') {
    throw "This environment needs manual setup. See README.md for Python 3.12 instructions."
}
if (Test-Path -LiteralPath (Join-Path $oldHome 'python.exe')) {
    & $launcher -I -S -c "pass"
    if ($LASTEXITCODE -eq 0) {
        Write-Host "$Target Python is already working. No changes made."
        exit 0
    }
    throw "The configured Python is still installed. No changes made. Check the environment in $folder."
}
$packages = Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime.*' |
    Where-Object { $_.PublisherId -eq '3k8sg7r9htsxt' -and $_.Architecture -eq 'X64' } |
    Sort-Object { [version]$_.Version } -Descending
foreach ($package in $packages) {
    $candidate = Join-Path $package.InstallLocation 'dependencies\python'
    $exe = Join-Path $candidate 'python.exe'
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { continue }
    & $exe -I -S -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)"
    if ($LASTEXITCODE -ne 0) { continue }

    $cached = & $exe -I -X utf8 (Join-Path $PSScriptRoot 'cache_runtime.py')
    if ($LASTEXITCODE -eq 0 -and $cached -match $stablePattern -and (Test-Path -LiteralPath $cached)) {
        $candidate = $cached
    } else {
        Write-Warning "Could not cache Python. Using the installed package for this repair."
    }
    $backup = "$cfg.$([guid]::NewGuid()).bak"
    $pending = "$backup.new"
    [IO.File]::WriteAllText($pending, $original.Replace($oldHome, $candidate))
    [IO.File]::Replace($pending, $cfg, $backup)
    try {
        & $launcher -I -c "import sys, ssl, sqlite3; sys.exit(0 if sys.prefix != sys.base_prefix else 1)"
        if ($LASTEXITCODE -ne 0) { throw "Could not start the repaired environment." }
    } catch {
        [IO.File]::Copy($backup, $cfg, $true)
        throw
    }
    Write-Host "Repaired $Target Python. Previous configuration saved at $backup"
    exit 0
}
throw "Compatible Python runtime unavailable. See README.md for Python 3.12 setup."
