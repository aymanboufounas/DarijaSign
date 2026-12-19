$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$compose = Join-Path $root 'docker\compose.yaml'
if (-not (Test-Path -LiteralPath (Join-Path $root '.git')) -or -not (Test-Path -LiteralPath $compose)) {
    throw 'Project root not found. Run cleanup.cmd from the DarijaSign repository.'
}

function Remove-ProjectItem($item) {
    # Remove links themselves, without following them outside the project.
    if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        Remove-Item -LiteralPath $item.FullName -Force
        return
    }
    if ($item.PSIsContainer) {
        foreach ($child in @(Get-ChildItem -LiteralPath $item.FullName -Force)) {
            Remove-ProjectItem $child
        }
    }
    Remove-Item -LiteralPath $item.FullName -Force
}

function Empty-ProjectStorage([string]$name, [string[]]$trackedDirectories) {
    $path = Join-Path $root $name
    if (-not (Test-Path -LiteralPath $path)) { return }
    $entry = Get-Item -LiteralPath $path -Force
    if (($entry.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0 -or -not $entry.PSIsContainer) {
        throw "Expected a real project directory: $path"
    }
    foreach ($child in @(Get-ChildItem -LiteralPath $path -Force)) {
        if ($child.PSIsContainer -and $child.Name -in $trackedDirectories -and
            ($child.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -eq 0) {
            foreach ($file in @(Get-ChildItem -LiteralPath $child.FullName -Force)) {
                if ($file.Name -ne '.gitkeep') { Remove-ProjectItem $file }
            }
        } else {
            Remove-ProjectItem $child
        }
    }
}

Write-Host 'Removing DarijaSign Docker containers, images and project database volume...'
Push-Location $root
try {
    & docker info --format '{{.ServerVersion}}' 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop and run cleanup.cmd again.' }
    & docker compose -p darijasign -f $compose --profile app --profile training --profile database down --rmi local --volumes --remove-orphans
    if ($LASTEXITCODE -ne 0) { throw 'Docker cleanup stopped; check the message above and retry.' }
    Write-Host 'Removing project datasets, trained models, virtual environments and local .env keys...'
    Empty-ProjectStorage 'data' @('raw', 'processed', 'manifests')
    Empty-ProjectStorage 'artifacts' @('models', 'metrics', 'plots')
    foreach ($relative in @('.venv', 'venv', 'env', '.darija', '.pytest_cache', 'node_modules', 'frontend\node_modules', 'frontend\dist')) {
        $path = Join-Path $root $relative
        if (Test-Path -LiteralPath $path) { Remove-ProjectItem (Get-Item -LiteralPath $path -Force) }
    }
    foreach ($entry in @(Get-ChildItem -LiteralPath $root -Force | Where-Object {
        $_.Name -match '^\.env(?:\..+)?$' -and $_.Name -ne '.env.example'
    })) { Remove-ProjectItem $entry }
    Write-Host 'Project cleanup finished. Source files and Git history remain.'
} finally {
    Pop-Location
}
