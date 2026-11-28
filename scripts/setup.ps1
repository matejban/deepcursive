<#
.SYNOPSIS
Idempotent setup script for DeepCursive on Windows (PowerShell, no Administrator required).

.DESCRIPTION
NOTE: This script was written without access to a Windows machine and has NOT been
executed on Windows yet. Please report any Windows-specific issues via GitHub Issues.

Creates .venv, installs deepcursive in editable mode, and prepares local data:
  - Default (basic): generic symbol bank (~1.1 MB) + owner handwriting style pack
    'zebornito' (~0.5 MB) from the private GitHub Release (tag 'mcp-beta' by
    default; override with $env:DEEPCURSIVE_RELEASE_TAG) via 'gh' or
    $env:DEEPCURSIVE_RELEASE_URL. On download failure, prints the real reason and
    stops instead of silently downloading 2.9 GB MathWriting (use -FromMathwriting
    explicitly or confirm interactively; SHA-256 failures never fall back).
  - -NoZebornito:    skip owner handwriting style pack 'zebornito'.
  - -WithModel:      formula model weights + isolated .venv-eval judge environment.
  - -WithScrawler:   clones Levos06/Scrawler-open into <data>\ext\Scrawler-open,
                     runs download_weights.py --bilingual, and runs 'npm ci' in
                     tools\mathjax when Node.js/npm is available.
  - -WithRemarkable: installs 'rmscene' for reMarkable .rmdoc export.
  - -WithMcp:        installs the optional 'mcp' SDK in .venv for Claude Code / Claude Desktop.
  - -FromMathwriting: build generic symbols from public Google MathWriting (~2.9 GB).
  - -DryRun:         prints planned actions and licenses without modifying files.

Never requires Administrator privileges and never deletes existing files in data\.
#>

[CmdletBinding()]
param(
    [switch]$WithModel,
    [ValidateSet("m-nosynth", "s-nosynth", "m")]
    [string]$Model = "m-nosynth",
    [switch]$WithScrawler,
    [switch]$NoZebornito,
    [switch]$WithRemarkable,
    [switch]$WithMcp,
    [switch]$FromMathwriting,
    [switch]$MathwritingExcerpt,
    [string]$DataDir = "",
    [string]$Python = "",
    [string]$EvalPython = "",
    [switch]$Force,
    [switch]$DryRun,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

if ($Help) {
    Get-Help $MyInvocation.MyCommand.Path -Detailed
    exit 0
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path

if ([string]::IsNullOrWhiteSpace($DataDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:DEEPCURSIVE_DATA)) {
        $DataDir = $env:DEEPCURSIVE_DATA
    } else {
        $DataDir = Join-Path $RepoRoot "data"
    }
}
$env:DEEPCURSIVE_DATA = $DataDir

function Test-PythonGe311 {
    param([string[]]$Cmd)
    try {
        $exe = $Cmd[0]
        $prefixArgs = @()
        if ($Cmd.Length -gt 1) { $prefixArgs = $Cmd[1..($Cmd.Length - 1)] }
        & $exe @prefixArgs -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Find-Python {
    if (-not [string]::IsNullOrWhiteSpace($Python)) {
        if (-not (Test-PythonGe311 @($Python))) {
            throw "Specified -Python must be Python >= 3.11: $Python"
        }
        return @($Python)
    }
    $candidates = @(
        @("py", "-3.13"),
        @("py", "-3.12"),
        @("py", "-3.11"),
        @("py", "-3"),
        @("python"),
        @("python3")
    )
    foreach ($cand in $candidates) {
        if (Get-Command $cand[0] -ErrorAction SilentlyContinue) {
            if (Test-PythonGe311 $cand) {
                return $cand
            }
        }
    }
    throw "Python >= 3.11 not found. Install Python 3.11+ from https://www.python.org/ and re-run."
}

function Find-EvalPython {
    param([string[]]$Fallback)
    if (-not [string]::IsNullOrWhiteSpace($EvalPython)) {
        if (-not (Test-PythonGe311 @($EvalPython))) {
            throw "Specified -EvalPython must be Python >= 3.11: $EvalPython"
        }
        return @($EvalPython)
    }
    if (Get-Command "py" -ErrorAction SilentlyContinue) {
        if (Test-PythonGe311 @("py", "-3.11")) {
            return @("py", "-3.11")
        }
    }
    return $Fallback
}

function Invoke-Py {
    param([string[]]$PyCmd, [string[]]$ArgsList)
    $exe = $PyCmd[0]
    $prefix = @()
    if ($PyCmd.Length -gt 1) { $prefix = $PyCmd[1..($PyCmd.Length - 1)] }
    & $exe @prefix @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $exe $($ArgsList -join ' ')"
    }
}

function Get-SizeHuman {
    param([string]$TargetPath)
    if (-not (Test-Path $TargetPath)) { return "-" }
    $bytes = (Get-ChildItem -LiteralPath $TargetPath -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $bytes) { $bytes = 0 }
    if ($bytes -ge 1GB) { return "{0:N1} GB" -f ($bytes / 1GB) }
    if ($bytes -ge 1MB) { return "{0:N1} MB" -f ($bytes / 1MB) }
    if ($bytes -ge 1KB) { return "{0:N1} KB" -f ($bytes / 1KB) }
    return "$bytes B"
}

$PyCmd = Find-Python
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
$VenvDc = Join-Path $VenvDir "Scripts\deepcursive.exe"
$EvalVenvDir = Join-Path $RepoRoot ".venv-eval"
$EvalPy = Join-Path $EvalVenvDir "Scripts\python.exe"
$EvalPip = Join-Path $EvalVenvDir "Scripts\pip.exe"

$extras = @()
if ($WithModel -or $WithScrawler) { $extras += "model" }
if ($WithRemarkable) { $extras += "remarkable" }
if ($WithMcp) { $extras += "mcp" }
$installSpec = "."
if ($extras.Count -gt 0) {
    $installSpec = ".[$($extras -join ',')]"
}

$actions = New-Object System.Collections.Generic.List[string]
$warnings = New-Object System.Collections.Generic.List[string]
$usedMathwritingFallback = $false
$includeZebornito = -not $NoZebornito

Write-Host "DeepCursive setup (Windows)"
Write-Host "  repo:     $RepoRoot"
Write-Host "  data dir: $DataDir"
Write-Host "  python:   $($PyCmd -join ' ')"
if ($DryRun) { Write-Host "  mode:     DRY RUN (no files or network will be touched)" }
Write-Host ""

# 1. .venv and editable install
if (Test-Path $VenvPy) {
    Write-Host "[1/4] .venv already exists: $VenvDir"
    $actions.Add(".venv: already present ($(Get-SizeHuman $VenvDir))")
} else {
    Write-Host "[1/4] Creating virtual environment at $VenvDir"
    if ($DryRun) {
        Write-Host "  [dry-run] $($PyCmd -join ' ') -m venv $VenvDir"
        $actions.Add(".venv: would create")
    } else {
        Invoke-Py $PyCmd @("-m", "venv", $VenvDir)
        $actions.Add(".venv: created")
    }
}

if ($DryRun) {
    Write-Host "  [dry-run] $VenvPip install -e '$installSpec'"
    if ($WithScrawler) { Write-Host "  [dry-run] $VenvPip install huggingface_hub" }
    $actions.Add("package install ($installSpec): would install/update")
} else {
    & $VenvPip install --disable-pip-version-check -e (Join-Path $RepoRoot $installSpec)
    if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
    if ($WithScrawler) {
        & $VenvPip install --disable-pip-version-check huggingface_hub
        if ($LASTEXITCODE -ne 0) { throw "pip install huggingface_hub failed" }
    }
    $actions.Add("package install ($installSpec): ready")
}

# 2. Basic data — generic symbol bank
$GenericBank = Join-Path $DataDir "styles\generic\bank.npz"
$MwFullSymbols = Join-Path $DataDir "mathwriting-2024\symbols"

Write-Host ""
Write-Host "[2/4] Generic handwritten symbol bank"
if ((-not $Force) -and (Test-Path $GenericBank)) {
    Write-Host "  Already present: $GenericBank"
    $actions.Add("generic symbols: already present ($(Get-SizeHuman (Join-Path $DataDir 'styles\generic')))")
} elseif ((-not $Force) -and (Test-Path $MwFullSymbols)) {
    if ($DryRun) {
        Write-Host "  [dry-run] Build generic bank from $MwFullSymbols"
        $actions.Add("generic symbols: would build from existing MathWriting")
    } else {
        & $VenvPy -c "from deepcursive.symbols import build_generic_bank; build_generic_bank()"
        if ($LASTEXITCODE -ne 0) { throw "build_generic_bank failed" }
        $actions.Add("generic symbols: built ($(Get-SizeHuman (Join-Path $DataDir 'styles\generic')))")
    }
} else {
    if ($DryRun) {
        if ($FromMathwriting) {
            Write-Host "  [dry-run] Download public MathWriting (~2.9 GB) and build generic bank"
        } elseif ($MathwritingExcerpt) {
            Write-Host "  [dry-run] Download MathWriting excerpt (~1 MB) and build bank"
        } else {
            Write-Host "  [dry-run] $VenvDc download-models --symbols --dest '$DataDir' (~1.1 MB; stops on failure unless -FromMathwriting)"
        }
        $actions.Add("generic symbols: would fetch/build")
    } else {
        New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
        $gotGeneric = $false
        if ((-not $FromMathwriting) -and (-not $MathwritingExcerpt)) {
            $dlArgs = @("download-models", "--symbols", "--dest", $DataDir)
            if ($Force) { $dlArgs += "--force" }
            $prevPref = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            $dlOutput = & $VenvDc @dlArgs 2>&1
            $dlRc = $LASTEXITCODE
            $ErrorActionPreference = $prevPref
            $dlText = ($dlOutput | Out-String).TrimEnd()
            if ($dlText) { Write-Host $dlText }
            if ($dlRc -eq 0) {
                $gotGeneric = $true
                $actions.Add("generic symbols: downloaded pre-built pack ($(Get-SizeHuman (Join-Path $DataDir 'styles\generic')))")
            } else {
                if (($dlRc -eq 3) -or ($dlText -match "SHA-256|SHA256SUMS")) {
                    throw "SHA-256 verification failed while downloading generic symbols (exit code $dlRc). Refusing to fall back to MathWriting."
                }
                Write-Host ""
                Write-Host "error: failed to download the pre-built generic symbol pack (exit code $dlRc)."
                Write-Host "How to proceed:"
                $relTag = if ([string]::IsNullOrWhiteSpace($env:DEEPCURSIVE_RELEASE_TAG)) { "mcp-beta" } else { $env:DEEPCURSIVE_RELEASE_TAG }
                Write-Host "  - Fix the error above (e.g. install GitHub CLI and run 'gh auth login', verify release tag '$relTag', or set `$env:DEEPCURSIVE_RELEASE_URL)."
                Write-Host "  - Or explicitly build generic symbols from public Google MathWriting (~2.9 GB): .\scripts\setup.ps1 -FromMathwriting"
                $isInteractive = [Environment]::UserInteractive -and (-not [Console]::IsInputRedirected)
                if ($isInteractive) {
                    $reply = Read-Host "Download public Google MathWriting (~2.9 GB) and build generic symbols locally instead? [y/N]"
                    if ($reply -match "^[yY](es)?$") {
                        $usedMathwritingFallback = $true
                    } else {
                        throw "generic symbol pack download failed (exit code $dlRc)"
                    }
                } else {
                    throw "generic symbol pack download failed (exit code $dlRc)"
                }
            }
        }
        if (-not $gotGeneric) {
            $mwScript = Join-Path $RepoRoot "scripts\download_mathwriting.py"
            if ($MathwritingExcerpt) {
                & $VenvPy $mwScript --excerpt
            } else {
                & $VenvPy $mwScript
            }
            if ($LASTEXITCODE -ne 0) { throw "download_mathwriting.py failed" }
            & $VenvPy -c "from deepcursive.symbols import build_generic_bank; build_generic_bank(force=True)"
            if ($LASTEXITCODE -ne 0) { throw "build_generic_bank failed" }
            $actions.Add("generic symbols: built from MathWriting")
        }
    }
}

# Owner handwriting style pack 'zebornito' (included by default; opt out with -NoZebornito)
$ZebBank = Join-Path $DataDir "styles\zebornito\bank.npz"
Write-Host ""
if (-not $includeZebornito) {
    Write-Host "[style] Owner handwriting style 'zebornito': skipped (-NoZebornito)"
} elseif ($FromMathwriting -or $MathwritingExcerpt -or $usedMathwritingFallback) {
    Write-Host "[style] Owner handwriting style 'zebornito': skipped (MathWriting-only mode)"
    $warnings.Add("Skipped style 'zebornito' because MathWriting-only mode was used. Run '.venv\Scripts\deepcursive.exe download-models --with-zebornito' when Release access is available.")
} elseif ((-not $Force) -and (Test-Path $ZebBank)) {
    Write-Host "[style] Owner handwriting style 'zebornito': already present ($ZebBank)"
    $actions.Add("style 'zebornito': already present ($(Get-SizeHuman (Join-Path $DataDir 'styles\zebornito')))")
} else {
    Write-Host "[style] Owner handwriting style pack 'zebornito'"
    if ($DryRun) {
        Write-Host "  [dry-run] $VenvDc download-models --with-zebornito --dest '$DataDir'"
        $actions.Add("style 'zebornito': would download")
    } else {
        $zebArgs = @("download-models", "--with-zebornito", "--dest", $DataDir)
        if ($Force) { $zebArgs += "--force" }
        & $VenvDc @zebArgs
        if ($LASTEXITCODE -ne 0) { throw "downloading style 'zebornito' failed (fix the error above or pass -NoZebornito)" }
        $actions.Add("style 'zebornito': ready ($(Get-SizeHuman (Join-Path $DataDir 'styles\zebornito')))")
    }
}

# 3. Optional -WithModel
Write-Host ""
if ($WithModel) {
    Write-Host "[3/4] Neural formula model ($Model) + TexTeller judge (.venv-eval)"
    $EvalPyCmd = Find-EvalPython $PyCmd
    if ($DryRun) {
        Write-Host "  [dry-run] $VenvDc download-models --model $Model --dest '$DataDir'"
        Write-Host "  [dry-run] Create $EvalVenvDir and install requirements-eval.txt"
        $actions.Add("formula model ($Model): would download")
        $actions.Add(".venv-eval: would create/install")
    } else {
        $modArgs = @("download-models", "--model", $Model, "--dest", $DataDir)
        if ($Force) { $modArgs += "--force" }
        & $VenvDc @modArgs
        if ($LASTEXITCODE -ne 0) { throw "download-models failed" }
        if (-not (Test-Path $EvalPy)) {
            Invoke-Py $EvalPyCmd @("-m", "venv", $EvalVenvDir)
        }
        $reqFile = Join-Path $RepoRoot "requirements-eval.txt"
        $stampFile = Join-Path $EvalVenvDir ".requirements-eval.sha256"
        $reqSha = (Get-FileHash -Algorithm SHA256 -Path $reqFile).Hash.ToLowerInvariant()
        if ((-not $Force) -and (Test-Path $stampFile) -and ((Get-Content $stampFile -Raw).Trim() -eq $reqSha)) {
            Write-Host "  .venv-eval already up to date."
        } else {
            & $EvalPip install --disable-pip-version-check -r $reqFile
            if ($LASTEXITCODE -ne 0) { throw "pip install requirements-eval.txt failed" }
            Set-Content -Path $stampFile -Value $reqSha -NoNewline
        }
        $actions.Add("formula model ($Model) + .venv-eval: ready")
    }
} else {
    Write-Host "[3/4] Formula model + judge: skipped (pass -WithModel to enable)"
}

# 4. Optional -WithScrawler
Write-Host ""
if ($WithScrawler) {
    $ScrawlerDir = Join-Path $DataDir "ext\Scrawler-open"
    Write-Host "[4/4] Scrawler-open"
    if ($DryRun) {
        Write-Host "  [dry-run] git clone https://github.com/Levos06/Scrawler-open.git '$ScrawlerDir'"
        Write-Host "  [dry-run] download_weights.py --bilingual + optional tools\mathjax npm ci"
        $actions.Add("Scrawler-open: would clone + download weights")
    } else {
        New-Item -ItemType Directory -Force -Path (Join-Path $DataDir "ext") | Out-Null
        if (-not (Test-Path $ScrawlerDir)) {
            & git clone --depth 1 https://github.com/Levos06/Scrawler-open.git $ScrawlerDir
            if ($LASTEXITCODE -ne 0) { throw "git clone Scrawler-open failed" }
        }
        Push-Location $ScrawlerDir
        try {
            & $VenvPy "download_weights.py" "--bilingual"
            if ($LASTEXITCODE -ne 0) { throw "Scrawler download_weights.py failed" }
        } finally {
            Pop-Location
        }
        $MathJaxDir = Join-Path $ScrawlerDir "tools\mathjax"
        if (Test-Path (Join-Path $MathJaxDir "package-lock.json")) {
            if ((Get-Command "node" -ErrorAction SilentlyContinue) -and (Get-Command "npm" -ErrorAction SilentlyContinue)) {
                if ($Force -or (-not (Test-Path (Join-Path $MathJaxDir "node_modules")))) {
                    Push-Location $MathJaxDir
                    try {
                        & npm ci --no-audit --no-fund
                    } finally {
                        Pop-Location
                    }
                }
            } else {
                $warnings.Add("Node.js/npm not found; skipped 'npm ci' in tools\mathjax (not needed for --glyph-source scrawler).")
            }
        }
        $actions.Add("Scrawler-open: ready ($(Get-SizeHuman $ScrawlerDir))")
    }
} else {
    Write-Host "[4/4] Scrawler-open: skipped (pass -WithScrawler to enable)"
}

Write-Host ""
Write-Host "============================================================"
Write-Host $(if ($DryRun) { "DeepCursive setup — DRY RUN summary" } else { "DeepCursive setup complete" })
Write-Host "============================================================"
foreach ($a in $actions) { Write-Host "  - $a" }
foreach ($w in $warnings) { Write-Host "  ! $w" }
Write-Host ""
Write-Host "Licenses:"
Write-Host "  - DeepCursive code:              MIT License (LICENSE)"
Write-Host "  - MathWriting & generic symbols: CC BY-NC-SA 4.0 (non-commercial only)"
if ($includeZebornito -and (-not $FromMathwriting) -and (-not $MathwritingExcerpt) -and (-not $usedMathwritingFallback)) {
    Write-Host "  - Style 'zebornito':             Author's personal handwriting with transcriptions (Matej Ban), shared with permission"
}
if ($WithModel) {
    Write-Host "  - Formula model weights:         CC BY-NC-SA 4.0 (non-commercial only)"
    Write-Host "  - TexTeller judge (.venv-eval):  Apache-2.0"
}
if ($WithScrawler) {
    Write-Host "  - Scrawler-open:                 Apache-2.0 code; bilingual/BRUSH weights non-commercial research only"
}
Write-Host ""
Write-Host "Next command to render a sample PDF:"
Write-Host "  .venv\Scripts\deepcursive.exe render examples\primjer.md -o outputs\primjer.pdf --verbose"
if ($includeZebornito -and (-not $FromMathwriting) -and (-not $MathwritingExcerpt) -and (-not $usedMathwritingFallback)) {
    Write-Host "  .venv\Scripts\deepcursive.exe render examples\primjer.md -o outputs\primjer-zebornito.pdf --style zebornito --verbose"
}
if ($WithMcp) {
    Write-Host ""
    Write-Host "Connect with Claude (MCP):"
    Write-Host "  Claude Code:    .venv\Scripts\deepcursive.exe mcp-config --client claude-code --write"
    Write-Host "  Claude Desktop: .venv\Scripts\deepcursive.exe mcp-config --client claude-desktop --write"
    Write-Host "  (omit --write to inspect the snippet without modifying any config file)"
}
