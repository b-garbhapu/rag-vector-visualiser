<#
.SYNOPSIS
    Restart the RAG Vector Visualiser backend and/or frontend dev servers.

.DESCRIPTION
    Stops any running server on port 8000 (FastAPI backend) and/or port 5173
    (Vite frontend), then launches fresh dev server windows. Uses the backend
    virtual environment's python.exe directly, so manual venv activation is not
    required.

.EXAMPLE
    .\restart.ps1           # Restart both backend and frontend (default)
    .\restart.ps1 --all     # Restart both backend and frontend
    .\restart.ps1 --be      # Restart backend only
    .\restart.ps1 --fe      # Restart frontend only
    .\restart.ps1 --stop    # Stop both servers without restarting
#>

$Target = if ($args.Count -gt 0) { [string]$args[0] } else { "--all" }

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$BackendPort = 8000
$FrontendPort = 5173
$BackendPython = Join-Path $RepoRoot "backend\.venv\Scripts\python.exe"
$FrontendDir = Join-Path $RepoRoot "frontend"

function Show-Usage {
    Write-Host @"
Usage: .\restart.ps1 [--all | --be | --fe | --stop | --help]

Options:
  --all,  -all,  all   Restart both backend and frontend (default)
  --be,   -be,   be    Restart backend only (FastAPI on port $BackendPort)
  --fe,   -fe,   fe    Restart frontend only (Vite on port $FrontendPort)
  --stop, -stop, stop  Stop running backend and frontend servers
  --help, -h           Show this help message
"@
}

function Stop-ServerWindows {
    param(
        [string]$WindowMarker,
        [string]$Label
    )

    $shells = Get-CimInstance Win32_Process -Filter "Name = 'pwsh.exe' OR Name = 'powershell.exe'" -ErrorAction SilentlyContinue
    $matches = $shells | Where-Object {
        $_.ProcessId -ne $PID -and $_.CommandLine -like "*$WindowMarker*"
    }
    foreach ($proc in $matches) {
        Write-Host "[$Label] Closing previous window (PID $($proc.ProcessId))..." -ForegroundColor Yellow
        cmd /c "taskkill /PID $($proc.ProcessId) /T /F >nul 2>&1" | Out-Null
    }
}

function Stop-BackendProcesses {
    Stop-ServerWindows -WindowMarker "RAG Backend (:$BackendPort)" -Label "Backend"
    Stop-PortListener -Port $BackendPort -Label "Backend"
    # Clean up uvicorn reloader processes AND any orphaned multiprocessing.spawn child workers
    $pythonProcs = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'python3.exe'" -ErrorAction SilentlyContinue
    $livePids = [System.Collections.Generic.HashSet[int]]::new()
    foreach ($p in $pythonProcs) { [void]$livePids.Add([int]$p.ProcessId) }

    $targets = $pythonProcs | Where-Object {
        ($_.CommandLine -like "*uvicorn*app.main:app*") -or
        ($_.CommandLine -like "*multiprocessing.spawn*" -and -not $livePids.Contains([int]$_.ParentProcessId))
    }
    foreach ($proc in $targets) {
        Write-Host "[Backend] Cleaning up stale process tree (PID $($proc.ProcessId))..." -ForegroundColor Yellow
        cmd /c "taskkill /PID $($proc.ProcessId) /T /F >nul 2>&1" | Out-Null
    }
}

function Stop-PortListener {
    param(
        [int]$Port,
        [string]$Label
    )

    $connections = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if (-not $connections) {
        Write-Host "[$Label] No process listening on port $Port." -ForegroundColor DarkGray
        return
    }

    $processIds = $connections | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($procId in $processIds) {
        if ($procId -le 0) { continue }
        $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
        if (-not $proc) {
            Write-Host "[$Label] PID $procId already exited." -ForegroundColor DarkGray
            continue
        }
        Write-Host "[$Label] Stopping $($proc.ProcessName) tree (PID $procId) on port $Port..." -ForegroundColor Yellow
        cmd /c "taskkill /PID $procId /T /F >nul 2>&1" | Out-Null
    }
}

function Get-ShellExe {
    if (Get-Command pwsh -ErrorAction SilentlyContinue) {
        return "pwsh"
    }
    return "powershell"
}

function Start-Backend {
    if (-not (Test-Path $BackendPython)) {
        throw "Backend virtualenv Python not found at '$BackendPython'. Set up the backend venv first (see README.md)."
    }

    $shellExe = Get-ShellExe
    $cmd = "Set-Location '$RepoRoot'; `$Host.UI.RawUI.WindowTitle = 'RAG Backend (:$BackendPort)'; & '$BackendPython' -m uvicorn app.main:app --app-dir backend --reload --port $BackendPort"
    Write-Host "[Backend] Starting FastAPI on http://127.0.0.1:$BackendPort ..." -ForegroundColor Green
    Start-Process -FilePath $shellExe -ArgumentList "-Command", $cmd | Out-Null
}

function Wait-ForBackend {
    param(
        [int]$TimeoutSeconds = 30,
        [int]$IntervalSeconds = 2
    )

    $healthUrl = "http://127.0.0.1:$BackendPort/api/health"
    Write-Host "[Backend] Waiting for $healthUrl (max ${TimeoutSeconds}s)..." -ForegroundColor DarkGray
    $elapsed = 0
    while ($elapsed -lt $TimeoutSeconds) {
        try {
            $resp = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 -ErrorAction Stop
            if ($resp.status -eq "ok") {
                Write-Host "[Backend] Ready (v$($resp.version)) after ${elapsed}s." -ForegroundColor Green
                return $true
            }
        } catch {
            # Backend still starting up
        }
        Start-Sleep -Seconds $IntervalSeconds
        $elapsed += $IntervalSeconds
    }

    Write-Host "[Backend] ERROR: Did not respond on $healthUrl within ${TimeoutSeconds}s. Check the 'RAG Backend (:$BackendPort)' window for logs." -ForegroundColor Red
    return $false
}

function Start-Frontend {
    if (-not (Test-Path $FrontendDir)) {
        throw "Frontend directory not found at '$FrontendDir'."
    }

    $shellExe = Get-ShellExe
    $cmd = "Set-Location '$FrontendDir'; `$Host.UI.RawUI.WindowTitle = 'RAG Frontend (:$FrontendPort)'; npm run dev"
    Write-Host "[Frontend] Starting Vite on http://localhost:$FrontendPort ..." -ForegroundColor Cyan
    Start-Process -FilePath $shellExe -ArgumentList "-Command", $cmd | Out-Null
}

function Show-Endpoints {
    param(
        [bool]$StartedBackend,
        [bool]$StartedFrontend
    )

    Write-Host ""
    Write-Host "Available URLs:" -ForegroundColor White
    if ($StartedFrontend) {
        Write-Host "  Frontend UI  : http://localhost:$FrontendPort/" -ForegroundColor Cyan
    }
    if ($StartedBackend) {
        Write-Host "  Backend API  : http://127.0.0.1:$BackendPort" -ForegroundColor Green
        Write-Host "  API Docs     : http://127.0.0.1:$BackendPort/docs" -ForegroundColor Green
    }
    Write-Host "  Ollama (ext) : http://localhost:11434" -ForegroundColor DarkGray
}

$normalized = $Target.Trim().ToLowerInvariant()

switch ($normalized) {
    { $_ -in @("--help", "-help", "-h", "help") } {
        Show-Usage
        exit 0
    }
    { $_ -in @("--all", "-all", "all", "") } {
        Stop-BackendProcesses
        Stop-ServerWindows -WindowMarker "RAG Frontend (:$FrontendPort)" -Label "Frontend"
        Stop-PortListener -Port $FrontendPort -Label "Frontend"
        Start-Sleep -Milliseconds 400
        Start-Backend
        [void](Wait-ForBackend -TimeoutSeconds 30 -IntervalSeconds 2)
        Start-Frontend
        Show-Endpoints -StartedBackend $true -StartedFrontend $true
    }
    { $_ -in @("--be", "-be", "be", "--backend", "backend") } {
        Stop-BackendProcesses
        Start-Sleep -Milliseconds 400
        Start-Backend
        [void](Wait-ForBackend -TimeoutSeconds 30 -IntervalSeconds 2)
        Show-Endpoints -StartedBackend $true -StartedFrontend $false
    }
    { $_ -in @("--fe", "-fe", "fe", "--frontend", "frontend") } {
        Stop-ServerWindows -WindowMarker "RAG Frontend (:$FrontendPort)" -Label "Frontend"
        Stop-PortListener -Port $FrontendPort -Label "Frontend"
        Start-Sleep -Milliseconds 300
        Start-Frontend
        Show-Endpoints -StartedBackend $false -StartedFrontend $true
    }
    { $_ -in @("--stop", "-stop", "stop") } {
        Stop-BackendProcesses
        Stop-ServerWindows -WindowMarker "RAG Frontend (:$FrontendPort)" -Label "Frontend"
        Stop-PortListener -Port $FrontendPort -Label "Frontend"
    }
    default {
        Write-Host "Unknown option: $Target" -ForegroundColor Red
        Show-Usage
        exit 1
    }
}
