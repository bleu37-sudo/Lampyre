@echo off
setlocal
chcp 65001 >nul

cd /d "%~dp0"
set "ROOT=%CD%"
set "ZIP=%ROOT%\lampyre.zip"
set "LAMPYRE_ROOT=%ROOT%"
set "LAMPYRE_ZIP=%ZIP%"

where git >nul 2>&1
if errorlevel 1 (
    echo [ERREUR] Git est requis pour construire lampyre.zip.
    exit /b 1
)

where powershell >nul 2>&1
if errorlevel 1 (
    echo [ERREUR] PowerShell est requis pour construire lampyre.zip.
    exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$root=$env:LAMPYRE_ROOT; $zip=$env:LAMPYRE_ZIP; $stage=Join-Path ([IO.Path]::GetTempPath()) ('LampyreBuild_' + [guid]::NewGuid().ToString('N')); try { New-Item -ItemType Directory -Path $stage -Force | Out-Null; $files=@(& git -C $root ls-files --cached --others --exclude-standard); if ($LASTEXITCODE -ne 0) { throw 'Impossible de lire la liste des fichiers du projet.' }; $files=$files | Sort-Object -Unique; $count=0; foreach ($relative in $files) { if (-not $relative -or $relative -eq 'lampyre.zip' -or $relative -eq 'lampyre.zip.sha256') { continue }; $source=Join-Path $root $relative; if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { continue }; $destination=Join-Path $stage $relative; New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null; Copy-Item -LiteralPath $source -Destination $destination -Force; $count++ }; if ($count -eq 0) { throw 'Aucun fichier du projet n''a ete trouve.' }; if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }; Add-Type -AssemblyName System.IO.Compression.FileSystem; [IO.Compression.ZipFile]::CreateFromDirectory($stage,$zip,[IO.Compression.CompressionLevel]::Optimal,$false); $hash=(Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant(); \"$hash  lampyre.zip\" | Set-Content -LiteralPath ($zip + '.sha256') -NoNewline -Encoding ascii; Write-Host ('Archive creee : ' + $zip); Write-Host ('SHA256 : ' + $hash); Write-Host ('Fichiers inclus : ' + $count) } catch { [Console]::Error.WriteLine('[ERREUR] ' + $_.Exception.Message); exit 1 } finally { if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force } }"

if errorlevel 1 (
    echo Construction de lampyre.zip impossible.
    exit /b 1
)

echo Termine.
