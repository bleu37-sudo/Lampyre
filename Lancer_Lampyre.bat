@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
title Lampyre - Retouche photo par IA locale

if defined LAMPYRE_APP_DIR (
    set "APP_DIR=%LAMPYRE_APP_DIR%"
) else (
    set "APP_DIR=%~dp0"
)
cd /d "%APP_DIR%"
set "RUNTIME_DIR=%APP_DIR%runtime"
set "DATA_DIR=%APP_DIR%data"
set "PY_EXE=%RUNTIME_DIR%\python.exe"
set "READY_MARKER=%RUNTIME_DIR%\.lampyre_ready"
set "REQUIREMENTS_FILE=%APP_DIR%requirements.txt"
set "CONSTRAINTS_FILE=%APP_DIR%constraints.txt"
set "TORCH_CONSTRAINTS_FILE="
set "SETUP_LOG=%DATA_DIR%\installation.log"
set "SETUP_ONLY=0"
set "CUDA_INDEX=cu124"
set "TORCH_VERSION=2.6.0"
set "TORCHVISION_VERSION=0.21.0"
set "GPU_NAME="
set "FAIL_REASON=Une erreur inattendue est survenue."
set "FAIL_SOLUTION=Relancez Lampyre. Si le probleme persiste, consultez le journal technique."

if not "%LAMPYRE_BATCH_ACTIVE_COPY%"=="1" (
    if not exist "%RUNTIME_DIR%" mkdir "%RUNTIME_DIR%" 2>nul
    set "ACTIVE_BATCH=%RUNTIME_DIR%\Lancer_Lampyre.active.bat"
    copy /y "%~f0" "!ACTIVE_BATCH!" >nul
    if !ERRORLEVEL! NEQ 0 (
        echo  [ERREUR] Le lanceur ne peut pas proteger son script actif.
        exit /b 1
    )
    set "LAMPYRE_APP_DIR=%APP_DIR%"
    set "LAMPYRE_BATCH_ACTIVE_COPY=1"
    call "!ACTIVE_BATCH!" %*
    set "LAUNCH_EXIT=!ERRORLEVEL!"
    exit /b !LAUNCH_EXIT!
)

if /i "%~1"=="--setup-only" set "SETUP_ONLY=1"
if "%LAMPYRE_SETUP_ONLY%"=="1" set "SETUP_ONLY=1"
if not exist "%DATA_DIR%" mkdir "%DATA_DIR%" 2>nul

call :show_header
echo  [1/2] Verification de votre carte graphique...

for /f "delims=" %%G in ('powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA|GeForce|RTX|Quadro|Tesla' } | Select-Object -ExpandProperty Name) -join '; '" 2^>nul') do (
    set "GPU_NAME=%%G"
)
if not defined GPU_NAME (
    for /f "skip=1 delims=" %%G in ('nvidia-smi --query-gpu=name --format=csv 2^>nul') do (
        if not defined GPU_NAME set "GPU_NAME=%%G"
    )
)

if not defined GPU_NAME (
    echo  [ERREUR] Aucune carte NVIDIA compatible n'a ete detectee.
    set "FAIL_REASON=Lampyre a besoin d'une carte graphique NVIDIA compatible CUDA."
    set "FAIL_SOLUTION=Verifiez la connexion de la carte, installez ou mettez a jour le pilote NVIDIA, puis redemarrez Windows."
    goto :fail
)

echo(!GPU_NAME! | findstr /I /C:"RTX 50" /C:"RTX50" /C:"Blackwell" /C:"B100" /C:"B200" /C:"GB200" >nul
if !ERRORLEVEL! EQU 0 set "CUDA_INDEX=cu128"

if exist "%PY_EXE%" (
    for /f "delims=" %%G in ('"%PY_EXE%" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2^>nul') do (
        if not defined GPU_NAME set "GPU_NAME=%%G"
    )
    echo(!GPU_NAME! | findstr /I /C:"RTX 50" /C:"RTX50" /C:"Blackwell" /C:"B100" /C:"B200" /C:"GB200" >nul
    if !ERRORLEVEL! EQU 0 set "CUDA_INDEX=cu128"
    for /f "tokens=1 delims=." %%C in ('"%PY_EXE%" -c "import torch; print(torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0)" 2^>nul') do (
        if %%C GEq 10 set "CUDA_INDEX=cu128"
    )
)

if "%CUDA_INDEX%"=="cu128" (
    set "TORCH_VERSION=2.7.1"
    set "TORCHVISION_VERSION=0.22.1"
)
set "TORCH_CONSTRAINTS_FILE=%APP_DIR%constraints-%CUDA_INDEX%.txt"

echo  [OK] Carte detectee : %GPU_NAME%
echo.
:verify_environment
echo  [2/2] Verification de l'environnement Lampyre...

if not exist "%PY_EXE%" goto :install_runtime
if not exist "%READY_MARKER%" goto :install_runtime

call :compute_requirements_hash
if %ERRORLEVEL% NEQ 0 goto :fail
set "READY_HASH="
set /p "READY_HASH="<"%READY_MARKER%" 2>nul
if /i not "%READY_HASH%"=="%REQUIREMENTS_HASH%" (
    echo  [A METTRE A JOUR] Les dependances de Lampyre ont change.
    goto :install_dependencies
)

"%PY_EXE%" -c "import torch" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo  [A REPARER] PyTorch ne se lance pas correctement.
    goto :install_runtime
)

"%PY_EXE%" -c "import sys,torch; ok=torch.cuda.is_available(); major=torch.cuda.get_device_capability(0)[0] if ok else 0; cuda=(torch.version.cuda or ''); expected=(major >= 10 and cuda.startswith('12.8')) or (5 <= major < 10 and cuda.startswith('12.4')); probe=ok and bool((torch.ones(1,device='cuda') + 1).item() == 2); sys.exit(0 if ok and probe and major >= 5 and expected else 1)" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo  [A REPARER] Le composant CUDA n'est pas compatible avec cette carte.
    goto :install_runtime
)

echo  [OK] Lampyre est pret a demarrer.
goto :start_app

:install_runtime
if not exist "%RUNTIME_DIR%" mkdir "%RUNTIME_DIR%"
> "%SETUP_LOG%" echo ====================================================================
>> "%SETUP_LOG%" echo Installation Lampyre - %DATE% %TIME%
>> "%SETUP_LOG%" echo Carte NVIDIA : %GPU_NAME%
>> "%SETUP_LOG%" echo CUDA : %CUDA_INDEX% - PyTorch : %TORCH_VERSION%
>> "%SETUP_LOG%" echo ====================================================================

echo.
echo =============================================================================
echo  INSTALLATION DE LAMPYRE
echo =============================================================================
echo.
echo  Cette operation automatique est necessaire seulement lors du premier
echo  lancement ou lorsque l'environnement doit etre repare.
echo.
echo  Conservez cette fenetre ouverte. Cela peut prendre plusieurs minutes.
echo  Les details techniques sont enregistres dans data\installation.log.
echo.

call :show_step "1/5" "Preparation de Python"
echo    Telechargement et installation de Python 3.11...
set "PY_ZIP=%RUNTIME_DIR%\py311.zip"
if exist "%PY_ZIP%" del /f /q "%PY_ZIP%" 2>nul

call :download_file "Python 3.11.9 embarque (Windows 64 bits)" "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip" "%PY_ZIP%" "32 Mo"
if not exist "%PY_ZIP%" (
    set "FAIL_REASON=Python n'a pas pu etre telecharge."
    set "FAIL_SOLUTION=Verifiez votre connexion Internet, puis relancez le programme."
    goto :fail
)

where tar.exe >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    tar.exe -xf "%PY_ZIP%" -C "%RUNTIME_DIR%" >> "%SETUP_LOG%" 2>&1
)
if not exist "%PY_EXE%" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Path $env:PY_ZIP -DestinationPath $env:RUNTIME_DIR -Force" >> "%SETUP_LOG%" 2>&1
)
del /f /q "%PY_ZIP%" 2>nul

if not exist "%PY_EXE%" (
    set "FAIL_REASON=Python a ete telecharge, mais n'a pas pu etre installe."
    set "FAIL_SOLUTION=Verifiez l'espace disque disponible et les droits d'acces au dossier Lampyre."
    goto :fail
)

set "PTH_FILE=%RUNTIME_DIR%\python311._pth"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = $env:PTH_FILE; $nl = [Environment]::NewLine; $txt = [System.IO.File]::ReadAllText($p).Replace('#import site', 'import site'); if (-not $txt.EndsWith($nl)) { $txt += $nl }; if ($txt -notmatch '(?m)^\.\.\r?$') { $txt += '..' + $nl }; [System.IO.File]::WriteAllText($p, $txt, (New-Object System.Text.UTF8Encoding($false)))" >> "%SETUP_LOG%" 2>&1
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=La configuration de Python a echoue."
    set "FAIL_SOLUTION=Verifiez que votre antivirus ou Windows ne bloque pas le dossier Lampyre."
    goto :fail
)

set "GET_PIP=%RUNTIME_DIR%\get-pip.py"
if exist "%GET_PIP%" del /f /q "%GET_PIP%" 2>nul
call :download_file "Outil d'installation pip pour Python" "https://bootstrap.pypa.io/get-pip.py" "%GET_PIP%" "2 Mo"
if not exist "%GET_PIP%" (
    set "FAIL_REASON=L'outil d'installation des bibliotheques n'a pas pu etre telecharge."
    set "FAIL_SOLUTION=Verifiez votre connexion Internet, puis relancez le programme."
    goto :fail
)

call :run_quiet "%PY_EXE%" "%GET_PIP%" --no-warn-script-location --disable-pip-version-check
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=L'initialisation des bibliotheques Python a echoue."
    set "FAIL_SOLUTION=Verifiez l'espace disque et votre connexion Internet, puis relancez le programme."
    goto :fail
)
del /f /q "%GET_PIP%" 2>nul
call :show_done

call :show_step "2/5" "Verification des composants Windows"
echo    Verification de Microsoft Visual C++ x64...
set "VC_REDIST=%RUNTIME_DIR%\vc_redist.x64.exe"
call :install_vc_redist
if %ERRORLEVEL% NEQ 0 goto :fail
call :show_done

if "%CUDA_INDEX%"=="cu128" (
    call :show_step "3/5" "Installation du moteur IA pour RTX 50"
) else (
    call :show_step "3/5" "Installation du moteur IA NVIDIA"
)
echo    Telechargement de PyTorch CUDA. Cette etape peut etre longue...
echo    Paquets : torch %TORCH_VERSION%, torchvision %TORCHVISION_VERSION% ^(plusieurs Go possibles^)
"%PY_EXE%" -m pip uninstall -y torch torchvision --disable-pip-version-check >> "%SETUP_LOG%" 2>&1
call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check --no-cache-dir --upgrade --force-reinstall --index-url "https://download.pytorch.org/whl/%CUDA_INDEX%" "torch==%TORCH_VERSION%" "torchvision==%TORCHVISION_VERSION%"
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=Le moteur graphique PyTorch n'a pas pu etre installe."
    set "FAIL_SOLUTION=Verifiez la connexion Internet et l'espace disque disponible, puis relancez le programme."
    goto :fail
)
call :show_done

call :show_step "4/5" "Installation des fonctions de Lampyre"
echo    Installation des bibliotheques necessaires a la retouche photo...
echo    Paquets : bibliotheques Lampyre depuis requirements.txt ^(plusieurs centaines de Mo possibles^)
if exist "%CONSTRAINTS_FILE%" (
    if exist "%TORCH_CONSTRAINTS_FILE%" (
        call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check -r "%REQUIREMENTS_FILE%" -c "%CONSTRAINTS_FILE%" -c "%TORCH_CONSTRAINTS_FILE%"
    ) else (
        call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check -r "%REQUIREMENTS_FILE%" -c "%CONSTRAINTS_FILE%"
    )
) else (
    call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check -r "%REQUIREMENTS_FILE%"
)
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=Les bibliotheques de Lampyre n'ont pas pu etre installees."
    set "FAIL_SOLUTION=Verifiez la connexion Internet et l'espace disque disponible, puis relancez le programme."
    goto :fail
)
call :show_done

call :show_step "5/5" "Test final de la carte NVIDIA"
echo    Verification du bon fonctionnement de l'acceleration graphique...
"%PY_EXE%" -c "import sys,torch; ok=torch.cuda.is_available(); major=torch.cuda.get_device_capability(0)[0] if ok else 0; cuda=(torch.version.cuda or ''); expected=(major >= 10 and cuda.startswith('12.8')) or (5 <= major < 10 and cuda.startswith('12.4')); probe=ok and bool((torch.ones(1,device='cuda') + 1).item() == 2); sys.exit(0 if ok and probe and major >= 5 and expected else 1)" >> "%SETUP_LOG%" 2>&1
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=CUDA n'arrive pas a utiliser la carte "%GPU_NAME%"."
    set "FAIL_SOLUTION=Mettez a jour le pilote NVIDIA, redemarrez Windows, puis relancez Lampyre."
    goto :fail
)
call :compute_requirements_hash
if %ERRORLEVEL% NEQ 0 goto :fail
> "%READY_MARKER%" echo %REQUIREMENTS_HASH%
call :show_done

echo.
echo =============================================================================
echo  INSTALLATION TERMINEE AVEC SUCCES
echo =============================================================================

:start_app
if "%SETUP_ONLY%"=="1" (
    echo.
    echo  L'environnement est installe et pret. Lampyre n'a pas ete lance.
    set "EXIT_CODE=0"
    goto :finish
)

echo.
echo  Demarrage de Lampyre...
echo  Votre navigateur va s'ouvrir automatiquement.
echo  Pour arreter Lampyre, fermez cette fenetre.
echo.
"%PY_EXE%" "%APP_DIR%launcher.py"

set "APP_EXIT=%ERRORLEVEL%"
if %APP_EXIT% EQU 3 (
    if "%LAMPYRE_BATCH_ACTIVE_COPY%"=="1" (
        set "LAMPYRE_BATCH_ACTIVE_COPY="
        call "%APP_DIR%\Lancer_Lampyre.bat"
        set "EXIT_CODE=!ERRORLEVEL!"
        goto :finish
    )
    goto :verify_environment
)
if %APP_EXIT% NEQ 0 (
    set "FAIL_REASON=Lampyre s'est arrete de maniere inattendue ^(code %APP_EXIT%^)."
    set "FAIL_SOLUTION=Consultez data\lampyre.log pour connaitre la cause precise."
    goto :fail
)
set "EXIT_CODE=0"
goto :finish

:install_dependencies
if not exist "%PY_EXE%" goto :install_runtime
>> "%SETUP_LOG%" echo ====================================================================
>> "%SETUP_LOG%" echo Mise a jour des dependances Lampyre - %DATE% %TIME%
>> "%SETUP_LOG%" echo ====================================================================
echo.
call :show_step "4/5" "Mise a jour des fonctions de Lampyre"
echo    Verification du moteur PyTorch CUDA...
echo    Paquets : torch %TORCH_VERSION%, torchvision %TORCHVISION_VERSION% ^(plusieurs Go possibles^)
call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check --no-cache-dir --upgrade --force-reinstall --index-url "https://download.pytorch.org/whl/%CUDA_INDEX%" "torch==%TORCH_VERSION%" "torchvision==%TORCHVISION_VERSION%"
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=Le moteur graphique PyTorch n'a pas pu etre mis a jour."
    set "FAIL_SOLUTION=Verifiez la connexion Internet et l'espace disque disponible, puis relancez le programme."
    goto :fail
)
echo    Installation des nouvelles bibliotheques necessaires...
echo    Paquets : bibliotheques Lampyre depuis requirements.txt ^(plusieurs centaines de Mo possibles^)
if exist "%CONSTRAINTS_FILE%" (
    if exist "%TORCH_CONSTRAINTS_FILE%" (
        call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check -r "%REQUIREMENTS_FILE%" -c "%CONSTRAINTS_FILE%" -c "%TORCH_CONSTRAINTS_FILE%"
    ) else (
        call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check -r "%REQUIREMENTS_FILE%" -c "%CONSTRAINTS_FILE%"
    )
) else (
    call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check -r "%REQUIREMENTS_FILE%"
)
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=Les nouvelles bibliotheques de Lampyre n'ont pas pu etre installees."
    set "FAIL_SOLUTION=Verifiez la connexion Internet et l'espace disque disponible, puis relancez le programme."
    goto :fail
)
call :compute_requirements_hash
if %ERRORLEVEL% NEQ 0 goto :fail
> "%READY_MARKER%" echo %REQUIREMENTS_HASH%
call :show_done
"%PY_EXE%" -c "import sys,torch; ok=torch.cuda.is_available(); major=torch.cuda.get_device_capability(0)[0] if ok else 0; cuda=(torch.version.cuda or ''); expected=(major >= 10 and cuda.startswith('12.8')) or (5 <= major < 10 and cuda.startswith('12.4')); probe=ok and bool((torch.ones(1,device='cuda') + 1).item() == 2); sys.exit(0 if ok and probe and major >= 5 and expected else 1)" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=Le moteur CUDA mis a jour n'est pas utilisable."
    set "FAIL_SOLUTION=Mettez a jour le pilote NVIDIA, redemarrez Windows, puis relancez Lampyre."
    goto :fail
)
goto :start_app

:download_file
setlocal
set "DL_LABEL=%~1"
set "DL_URL=%~2"
set "DL_OUT=%~3"
set "DL_FALLBACK=%~4"
echo    Telechargement : %DL_LABEL%

for /f "delims=" %%S in ('powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; try { $r=Invoke-WebRequest -Method Head -UseBasicParsing -Uri $env:DL_URL -MaximumRedirection 5 -TimeoutSec 20 -ErrorAction Stop; $bytes=0; $value=$r.Headers['Content-Length']; if ($value) { [long]::TryParse([string]$value,[ref]$bytes) | Out-Null }; if ($bytes -gt 0) { if ($bytes -ge 1GB) { '{0:N1} Go' -f ($bytes/1GB) } elseif ($bytes -ge 1MB) { '{0:N0} Mo' -f ($bytes/1MB) } elseif ($bytes -ge 1KB) { '{0:N0} Ko' -f ($bytes/1KB) } else { '{0} octets' -f $bytes } } else { Write-Host $env:DL_FALLBACK } } catch { Write-Host $env:DL_FALLBACK }" 2^>nul') do (
    echo        Taille approximative : %%S
)

where curl.exe >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    curl.exe -fL --progress-bar --connect-timeout 15 --max-time 600 --retry 3 --retry-delay 2 -o "%DL_OUT%" "%DL_URL%"
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='Continue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri $env:DL_URL -OutFile $env:DL_OUT"
)
if exist "%DL_OUT%" (
    for %%F in ("%DL_OUT%") do echo        Telecharge : %%~zF octets
)
endlocal & exit /b 0

:install_vc_redist
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -Command "$r=Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64' -ErrorAction SilentlyContinue; if ($r -and $r.Installed -eq 1) { exit 0 }; exit 1" >> "%SETUP_LOG%" 2>&1
if %ERRORLEVEL% EQU 0 (
    echo    Composant Windows deja installe.
    endlocal & exit /b 0
)

if exist "%VC_REDIST%" del /f /q "%VC_REDIST%" 2>nul
echo    Telechargement du composant Microsoft...
call :download_file "Composant Microsoft Visual C++ Redistributable x64" "https://aka.ms/vs/17/release/vc_redist.x64.exe" "%VC_REDIST%" "25 Mo"
if not exist "%VC_REDIST%" (
    endlocal & set "FAIL_REASON=Le composant Microsoft Visual C++ n'a pas pu etre telecharge." & set "FAIL_SOLUTION=Verifiez votre connexion Internet, puis relancez le programme." & exit /b 1
)

echo    Installation du composant Microsoft...
"%VC_REDIST%" /install /quiet /norestart >> "%SETUP_LOG%" 2>&1
set "VC_EXIT=%ERRORLEVEL%"
if not "%VC_EXIT%"=="0" if not "%VC_EXIT%"=="3010" (
    del /f /q "%VC_REDIST%" 2>nul
    endlocal & set "FAIL_REASON=L'installation du composant Microsoft Visual C++ a echoue." & set "FAIL_SOLUTION=Relancez Lancer_Lampyre.bat en tant qu'administrateur." & exit /b 1
)
del /f /q "%VC_REDIST%" 2>nul
endlocal & exit /b 0

:run_quiet
setlocal
set "LAMPYRE_RUN_EXE=%~1"
set "LAMPYRE_RUN_ARGS="
shift
:collect_run_args
if "%~1"=="" goto :execute_quiet
set "LAMPYRE_RUN_ARGS=!LAMPYRE_RUN_ARGS! %1"
shift
goto :collect_run_args

:execute_quiet
powershell -NoProfile -ExecutionPolicy Bypass -Command "$psi=New-Object System.Diagnostics.ProcessStartInfo; $psi.FileName=$env:LAMPYRE_RUN_EXE; $psi.Arguments=$env:LAMPYRE_RUN_ARGS; $psi.UseShellExecute=$false; $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true; $process=New-Object System.Diagnostics.Process; $process.StartInfo=$psi; $stdoutHandler={ param($sender,$args); if ($args.Data) { Write-Host $args.Data; Add-Content -LiteralPath $env:SETUP_LOG $args.Data } }; $stderrHandler={ param($sender,$args); if ($args.Data) { Write-Host $args.Data; Add-Content -LiteralPath $env:SETUP_LOG $args.Data } }; Register-ObjectEvent -InputObject $process -EventName OutputDataReceived -Action $stdoutHandler | Out-Null; Register-ObjectEvent -InputObject $process -EventName ErrorDataReceived -Action $stderrHandler | Out-Null; try { $process.Start() | Out-Null; $process.BeginOutputReadLine(); $process.BeginErrorReadLine(); $process.WaitForExit(); exit $process.ExitCode } catch { $_ | Out-String | Add-Content -LiteralPath $env:SETUP_LOG; exit 1 }"
set "RUN_EXIT=%ERRORLEVEL%"
endlocal & exit /b %RUN_EXIT%

:show_header
cls
echo =============================================================================
echo                              L A M P Y R E
echo                       Retouche photo par IA locale
echo =============================================================================
echo.
exit /b 0

:show_step
echo.
echo  [%~1] %~2
exit /b 0

:show_done
echo         [TERMINE]
exit /b 0

:compute_requirements_hash
set "REQUIREMENTS_HASH="
for /f "usebackq delims=" %%H in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "$bytes = [IO.File]::ReadAllBytes($env:REQUIREMENTS_FILE); if (Test-Path -LiteralPath $env:CONSTRAINTS_FILE) { $bytes += [IO.File]::ReadAllBytes($env:CONSTRAINTS_FILE) }; if (Test-Path -LiteralPath $env:TORCH_CONSTRAINTS_FILE) { $bytes += [IO.File]::ReadAllBytes($env:TORCH_CONSTRAINTS_FILE) }; $sha = [Security.Cryptography.SHA256]::Create(); try { ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '') } finally { $sha.Dispose() }" 2^>nul`) do set "REQUIREMENTS_HASH=%%H"
if not defined REQUIREMENTS_HASH (
    set "FAIL_REASON=Le fichier requirements.txt ne peut pas etre lu."
    set "FAIL_SOLUTION=Retablissez les fichiers de Lampyre, puis relancez le programme."
    exit /b 1
)
exit /b 0

:fail
echo.
echo =============================================================================
echo  LAMPYRE N'A PAS PU DEMARRER
echo =============================================================================
echo.
echo  Motif : %FAIL_REASON%
echo  Que faire : %FAIL_SOLUTION%
echo.
if exist "%SETUP_LOG%" echo  Journal technique : data\installation.log
if exist "%DATA_DIR%\lampyre.log" echo  Journal application : data\lampyre.log
set "EXIT_CODE=1"

:finish
echo.
if not "%LAMPYRE_NO_PAUSE%"=="1" pause
exit /b %EXIT_CODE%
