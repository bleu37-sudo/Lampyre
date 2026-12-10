@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
title Lampyre - Retouche photo par IA locale

cd /d "%~dp0"
set "APP_DIR=%~dp0"
set "RUNTIME_DIR=%APP_DIR%runtime"
set "DATA_DIR=%APP_DIR%data"
set "PY_EXE=%RUNTIME_DIR%\python.exe"
set "READY_MARKER=%RUNTIME_DIR%\.lampyre_ready"
set "SETUP_LOG=%DATA_DIR%\installation.log"
set "SETUP_ONLY=0"
set "CUDA_INDEX=cu124"
set "TORCH_VERSION=2.6.0"
set "TORCHVISION_VERSION=0.21.0"
set "GPU_NAME="
set "FAIL_REASON=Une erreur inattendue est survenue."
set "FAIL_SOLUTION=Relancez Lampyre. Si le probleme persiste, consultez le journal technique."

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

echo  [OK] Carte detectee : %GPU_NAME%
echo.
echo  [2/2] Verification de l'environnement Lampyre...

if not exist "%PY_EXE%" goto :install_runtime
if not exist "%READY_MARKER%" goto :install_runtime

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

where curl.exe >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    curl.exe -fsSL --retry 3 --retry-delay 2 -o "%PY_ZIP%" "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip" >> "%SETUP_LOG%" 2>&1
)
if not exist "%PY_ZIP%" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip' -OutFile $env:PY_ZIP" >> "%SETUP_LOG%" 2>&1
)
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
where curl.exe >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    curl.exe -fsSL --retry 3 --retry-delay 2 -o "%GET_PIP%" "https://bootstrap.pypa.io/get-pip.py" >> "%SETUP_LOG%" 2>&1
)
if not exist "%GET_PIP%" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile $env:GET_PIP" >> "%SETUP_LOG%" 2>&1
)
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
call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check -r "%APP_DIR%requirements.txt"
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
echo ready> "%READY_MARKER%"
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
if %APP_EXIT% NEQ 0 (
    set "FAIL_REASON=Lampyre s'est arrete de maniere inattendue ^(code %APP_EXIT%^)."
    set "FAIL_SOLUTION=Consultez data\lampyre.log pour connaitre la cause precise."
    goto :fail
)
set "EXIT_CODE=0"
goto :finish

:install_vc_redist
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -Command "$r=Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64' -ErrorAction SilentlyContinue; if ($r -and $r.Installed -eq 1) { exit 0 }; exit 1" >> "%SETUP_LOG%" 2>&1
if %ERRORLEVEL% EQU 0 (
    echo    Composant Windows deja installe.
    endlocal & exit /b 0
)

if exist "%VC_REDIST%" del /f /q "%VC_REDIST%" 2>nul
echo    Telechargement du composant Microsoft...
where curl.exe >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    curl.exe -fsSL --connect-timeout 15 --max-time 300 --retry 3 --retry-delay 2 -o "%VC_REDIST%" "https://aka.ms/vs/17/release/vc_redist.x64.exe" >> "%SETUP_LOG%" 2>&1
)
if not exist "%VC_REDIST%" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile $env:VC_REDIST" >> "%SETUP_LOG%" 2>&1
)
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
powershell -NoProfile -ExecutionPolicy Bypass -Command "$stdout=[IO.Path]::GetTempFileName(); $stderr=[IO.Path]::GetTempFileName(); try { $process=Start-Process -FilePath $env:LAMPYRE_RUN_EXE -ArgumentList $env:LAMPYRE_RUN_ARGS -PassThru -NoNewWindow -RedirectStandardOutput $stdout -RedirectStandardError $stderr; Write-Host -NoNewline '   Travail en cours'; while (-not $process.HasExited) { Write-Host -NoNewline '.'; Start-Sleep -Milliseconds 1500 }; $process.WaitForExit(); Write-Host; Get-Content -LiteralPath $stdout -ErrorAction SilentlyContinue | Add-Content -LiteralPath $env:SETUP_LOG; Get-Content -LiteralPath $stderr -ErrorAction SilentlyContinue | Add-Content -LiteralPath $env:SETUP_LOG; exit $process.ExitCode } catch { $_ | Out-String | Add-Content -LiteralPath $env:SETUP_LOG; exit 1 } finally { Remove-Item -LiteralPath $stdout,$stderr -Force -ErrorAction SilentlyContinue }"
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
