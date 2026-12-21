@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul

rem Execute depuis une copie temporaire pour proteger ce lanceur pendant une mise a jour.
if not "%LAMPYRE_SERVICE_BATCH_ACTIVE_COPY%"=="1" (
    set "LAMPYRE_SERVICE_APP_DIR=%~dp0"
    set "ACTIVE_SERVICE_BATCH=%TEMP%\Service_web.active.bat"
    copy /y "%~f0" "!ACTIVE_SERVICE_BATCH!" >nul 2>&1
    if exist "!ACTIVE_SERVICE_BATCH!" (
        set "LAMPYRE_SERVICE_BATCH_ACTIVE_COPY=1"
        call "!ACTIVE_SERVICE_BATCH!" %*
        exit /b !ERRORLEVEL!
    )
)

if defined LAMPYRE_SERVICE_APP_DIR (
    set "SERVICE_APP_DIR=%LAMPYRE_SERVICE_APP_DIR%"
) else (
    set "SERVICE_APP_DIR=%~dp0"
)
cd /d "%SERVICE_APP_DIR%"
title Lampyre - Service web Cloudflare Tunnel

echo =============================================================================
echo                    L A M P Y R E - S E R V I C E   W E B
echo =============================================================================
echo.
echo Le serveur ecoute localement sur 127.0.0.1:38888.
echo Les filtres Host et Origin sont desactives pour permettre un tunnel Cloudflare.
echo N'exposez cette URL Cloudflare qu'aux personnes autorisees.
echo.

set "LAMPYRE_DISABLE_SOURCE_FILTERS=1"
set "LAMPYRE_NO_BROWSER=1"
set "LAMPYRE_PORT=38888"

rem Code administrateur pour les sessions distantes : conserve dans data\admin_code.txt
rem (modifiable), genere aleatoirement au premier lancement.
set "ADMIN_CODE_FILE=%SERVICE_APP_DIR%data\admin_code.txt"
if not defined LAMPYRE_ADMIN_CODE (
    if exist "%ADMIN_CODE_FILE%" set /p "LAMPYRE_ADMIN_CODE="<"%ADMIN_CODE_FILE%"
)
if not defined LAMPYRE_ADMIN_CODE (
    for /f "delims=" %%C in ('powershell -NoProfile -Command "[guid]::NewGuid().ToString('N').Substring(0,16)"') do set "LAMPYRE_ADMIN_CODE=%%C"
    if not exist "%SERVICE_APP_DIR%data" mkdir "%SERVICE_APP_DIR%data"
    > "%ADMIN_CODE_FILE%" echo !LAMPYRE_ADMIN_CODE!
)
if not defined LAMPYRE_ADMIN_CODE (
    echo [ERREUR] Impossible de definir le code administrateur.
    exit /b 1
)
set "LAMPYRE_ADMIN_CODE_FILE=%ADMIN_CODE_FILE%"

call "%SERVICE_APP_DIR%Lancer_Lampyre.bat" %*
exit /b %ERRORLEVEL%
