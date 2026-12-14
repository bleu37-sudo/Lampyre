@echo off
rem Active le contexte local et l'expansion retardee des variables dans les boucles.
setlocal EnableDelayedExpansion
chcp 65001 >nul
title Lampyre - Retouche photo par IA locale

rem Execute depuis une copie temporaire pour proteger Lancer_Lampyre.bat pendant une mise a jour.
if not "%LAMPYRE_BATCH_ACTIVE_COPY%"=="1" (
    set "LAMPYRE_APP_DIR=%~dp0"
    set "ACTIVE_BATCH=%TEMP%\Lancer_Lampyre.active.bat"
    copy /y "%~f0" "!ACTIVE_BATCH!" >nul 2>&1
    if exist "!ACTIVE_BATCH!" (
        set "LAMPYRE_BATCH_ACTIVE_COPY=1"
        call "!ACTIVE_BATCH!" %*
        exit /b !ERRORLEVEL!
    )
)

rem L'environnement peut etre force par l'interface de mise a jour ; sinon le dossier
rem du fichier .bat est utilise comme racine de l'application.
rem LAMPYRE_APP_DIR est une variable d'environnement externe facultative.
rem APP_DIR contient le chemin absolu de la racine de Lampyre, avec son antislash final.
if defined LAMPYRE_APP_DIR (
    set "APP_DIR=%LAMPYRE_APP_DIR%"
) else (
    set "APP_DIR=%~dp0"
)
cd /d "%APP_DIR%"

rem Tous les outils Python restent dans le dossier runtime afin de ne modifier ni
rem le Python systeme ni les bibliotheques deja installees sur Windows.
rem RUNTIME_DIR contient le Python portable et ses paquets.
set "RUNTIME_DIR=%APP_DIR%runtime"
rem DATA_DIR contient les modeles, la configuration et les journaux utilisateur.
set "DATA_DIR=%APP_DIR%data"
rem PY_EXE pointe vers l'interpreteur Python embarque.
set "PY_EXE=%RUNTIME_DIR%\python.exe"
rem READY_MARKER stocke le hash des dependances ayant servi a preparer runtime.
set "READY_MARKER=%RUNTIME_DIR%\.lampyre_ready"
rem REQUIREMENTS_FILE liste les bibliotheques Python de l'application.
set "REQUIREMENTS_FILE=%APP_DIR%requirements.txt"
rem CONSTRAINTS_FILE fixe les versions communes compatibles avec Lampyre.
set "CONSTRAINTS_FILE=%APP_DIR%constraints.txt"
rem VERSION_FILE contient la version courante de Lampyre.
set "VERSION_FILE=%APP_DIR%VERSION"
set "LAMPYRE_VERSION="
if exist "%VERSION_FILE%" set /p "LAMPYRE_VERSION="<"%VERSION_FILE%" 2>nul
if not defined LAMPYRE_VERSION set "LAMPYRE_VERSION=Inconnue"
rem TORCH_CONSTRAINTS_FILE sera choisi selon la version CUDA du GPU.
set "TORCH_CONSTRAINTS_FILE="
rem SETUP_LOG recoit le detail des installations et mises a jour.
set "SETUP_LOG=%DATA_DIR%\installation.log"
rem SETUP_ONLY vaut 1 lorsque le script doit verifier sans lancer l'application.
set "SETUP_ONLY=0"
rem CUDA_INDEX designe l'index de paquets PyTorch ; cu124 est la valeur par defaut.
set "CUDA_INDEX=cu124"
rem TORCH_VERSION contient la version PyTorch attendue pour CUDA_INDEX.
set "TORCH_VERSION=2.6.0"
rem TORCHVISION_VERSION contient la version torchvision associee a PyTorch.
set "TORCHVISION_VERSION=0.21.0"
rem GPU_NAME recoit le nom de la premiere carte NVIDIA detectee.
set "GPU_NAME="
rem FAIL_REASON contient le message principal affiche en cas d'erreur.
set "FAIL_REASON=Une erreur inattendue est survenue."
rem FAIL_SOLUTION contient l'action proposee a l'utilisateur apres une erreur.
set "FAIL_SOLUTION=Relancez Lampyre. Si le probleme persiste, consultez le journal technique."

rem --setup-only installe/verifie l'environnement sans demarrer l'interface.
rem LAMPYRE_SETUP_ONLY permet d'activer le meme mode sans argument de ligne de commande.
if /i "%~1"=="--setup-only" set "SETUP_ONLY=1"
if "%LAMPYRE_SETUP_ONLY%"=="1" set "SETUP_ONLY=1"
if not exist "%DATA_DIR%" mkdir "%DATA_DIR%" 2>nul

call :show_header
echo  [1/4] Verification de votre carte graphique...

rem Detection directe via nvidia-smi (rapide, sans demarrer Python ni PyTorch).
where nvidia-smi >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    for /f "delims=" %%G in ('nvidia-smi --query-gpu=name --format=csv^,noheader 2^>nul') do (
        if not defined GPU_NAME set "GPU_NAME=%%G"
    )
    for /f "tokens=1 delims=." %%C in ('nvidia-smi --query-gpu=compute_cap --format=csv^,noheader 2^>nul') do (
        if %%C GEq 10 set "CUDA_INDEX=cu128"
    )
)

rem Repli via CIM Windows uniquement si nvidia-smi n'a rien renvoye.
if not defined GPU_NAME (
    for /f "delims=" %%G in ('powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA|GeForce|RTX|Quadro|Tesla' } | Select-Object -ExpandProperty Name) -join '; '" 2^>nul') do (
        set "GPU_NAME=%%G"
    )
)

if not defined GPU_NAME (
    echo  [ERREUR] Aucune carte NVIDIA compatible n'a ete detectee.
    set "FAIL_REASON=Lampyre a besoin d'une carte graphique NVIDIA compatible CUDA."
    set "FAIL_SOLUTION=Verifiez la connexion de la carte, installez ou mettez a jour le pilote NVIDIA, puis redemarrez Windows."
    goto :fail
)

rem Les RTX 50/Blackwell utilisent les paquets CUDA 12.8 ; les autres GPU
rem NVIDIA conservent CUDA 12.4.
echo(!GPU_NAME! | findstr /I /C:"RTX 50" /C:"RTX50" /C:"Blackwell" /C:"B100" /C:"B200" /C:"GB200" >nul
if !ERRORLEVEL! EQU 0 set "CUDA_INDEX=cu128"

if "%CUDA_INDEX%"=="cu128" (
    set "TORCH_VERSION=2.7.1"
    set "TORCHVISION_VERSION=0.22.1"
)
set "TORCH_CONSTRAINTS_FILE=%APP_DIR%constraints-%CUDA_INDEX%.txt"

echo  [OK] Carte detectee : %GPU_NAME%
echo.
:verify_environment
echo  [2/4] Verification des dependances Lampyre...

rem Un runtime absent ou un marqueur non ecrit declenche l'installation complete.
if not exist "%PY_EXE%" goto :install_runtime
if not exist "%READY_MARKER%" goto :install_runtime

call :compute_requirements_hash
rem ERRORLEVEL est la variable automatique de Windows pour le dernier code de retour.
if %ERRORLEVEL% NEQ 0 goto :fail

rem Le marqueur contient le hash des dependances avec lesquelles l'environnement
rem a ete prepare. Il evite de reinstaller tout l'environnement a chaque lancement.
rem READY_HASH contient le hash lu depuis READY_MARKER.
set "READY_HASH="
set /p "READY_HASH="<"%READY_MARKER%" 2>nul
if /i not "%READY_HASH%"=="%REQUIREMENTS_HASH%" (
    echo  [A METTRE A JOUR] Les dependances de Lampyre ont change.
    goto :install_dependencies
)

echo  [3/4] Verification des composants installes...

rem Cette verification volontairement statique evite de demarrer PyTorch deux fois
rem avant le lancement reel de l'application.
if not exist "%RUNTIME_DIR%\Lib\site-packages\torch\__init__.py" (
    echo  [A REPARER] PyTorch ne se lance pas correctement.
    goto :install_runtime
)
if not exist "%RUNTIME_DIR%\Lib\site-packages\torch\lib\torch_cuda.dll" (
    echo  [A REPARER] Le composant CUDA PyTorch est absent.
    goto :install_runtime
)

echo  [4/4] Finalisation du demarrage...
goto :start_app

:install_runtime
rem Installation complete : Python portable, pip, bibliotheques Windows,
rem PyTorch CUDA puis les dependances de Lampyre.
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
rem PY_ZIP est le chemin temporaire de l'archive Python portable.
set "PY_ZIP=%RUNTIME_DIR%\py311.zip"
if exist "%PY_ZIP%" del /f /q "%PY_ZIP%" 2>nul

call :download_file "Python 3.11.9 embarque (Windows 64 bits)" "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip" "%PY_ZIP%" "32 Mo"
if not exist "%PY_ZIP%" (
    set "FAIL_REASON=Python n'a pas pu etre telecharge."
    set "FAIL_SOLUTION=Verifiez votre connexion Internet, puis relancez le programme."
    goto :fail
)

where tar.exe >nul 2>&1
rem Windows fournit generalement tar ; Expand-Archive sert de solution de repli.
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

rem PTH_FILE est le fichier de configuration du Python portable.
set "PTH_FILE=%RUNTIME_DIR%\python311._pth"
rem Le Python portable ne charge pas "site" par defaut. Cette modification permet
rem a pip et aux bibliotheques de site-packages de fonctionner.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = $env:PTH_FILE; $nl = [Environment]::NewLine; $txt = [System.IO.File]::ReadAllText($p).Replace('#import site', 'import site'); if (-not $txt.EndsWith($nl)) { $txt += $nl }; if ($txt -notmatch '(?m)^\.\.\r?$') { $txt += '..' + $nl }; [System.IO.File]::WriteAllText($p, $txt, (New-Object System.Text.UTF8Encoding($false)))" >> "%SETUP_LOG%" 2>&1
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=La configuration de Python a echoue."
    set "FAIL_SOLUTION=Verifiez que votre antivirus ou Windows ne bloque pas le dossier Lampyre."
    goto :fail
)

rem GET_PIP est le script temporaire qui installe pip dans le Python portable.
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
rem VC_REDIST est le programme temporaire du runtime Visual C++ x64.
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
if not exist "%RUNTIME_DIR%\Lib\site-packages\torch\lib\torch_cuda.dll" (
    set "FAIL_REASON=CUDA n'arrive pas a utiliser la carte "%GPU_NAME%"."
    set "FAIL_SOLUTION=Mettez a jour le pilote NVIDIA, redemarrez Windows, puis relancez Lampyre."
    goto :fail
)
call :compute_requirements_hash
if %ERRORLEVEL% NEQ 0 goto :fail
rem Le marqueur n'est ecrit qu'apres la reussite de toutes les etapes.
> "%READY_MARKER%" echo %REQUIREMENTS_HASH%
call :show_done

echo.
echo =============================================================================
echo  INSTALLATION TERMINEE AVEC SUCCES
echo =============================================================================

:start_app
rem Ce mode sert aux installations et aux tests automatiques.
if "%SETUP_ONLY%"=="1" (
    echo.
    echo  [4/4] L'environnement est installe et pret. Lampyre n'a pas ete lance.
    rem EXIT_CODE est le code renvoye par le script lors de sa fermeture.
    set "EXIT_CODE=0"
    goto :finish
)

echo.
echo  Demarrage de Lampyre...
echo  Votre navigateur va s'ouvrir automatiquement.
echo  Pour arreter Lampyre, fermez cette fenetre.
echo.
"%PY_EXE%" "%APP_DIR%launcher.py"

rem APP_EXIT memorise le code renvoye par l'application Python.
set "APP_EXIT=%ERRORLEVEL%"
rem Le code 3 est emis lorsqu'une mise a jour a demande un redemarrage propre.
if %APP_EXIT% EQU 3 (
    set "LAMPYRE_BATCH_ACTIVE_COPY="
    call "%APP_DIR%\Lancer_Lampyre.bat"
    set "EXIT_CODE=!ERRORLEVEL!"
    goto :finish
)
if %APP_EXIT% NEQ 0 (
    set "FAIL_REASON=Lampyre s'est arrete de maniere inattendue ^(code %APP_EXIT%^)."
    set "FAIL_SOLUTION=Consultez data\lampyre.log pour connaitre la cause precise."
    goto :fail
)
set "EXIT_CODE=0"
goto :finish

:install_dependencies
rem Mise a jour incrementale lorsque requirements.txt ou ses contraintes ont change.
if not exist "%PY_EXE%" goto :install_runtime
>> "%SETUP_LOG%" echo ====================================================================
>> "%SETUP_LOG%" echo Mise a jour des dependances Lampyre - %DATE% %TIME%
>> "%SETUP_LOG%" echo ====================================================================
echo.
call :show_step "1/3" "Mise a jour du moteur PyTorch CUDA"
echo    Verification du moteur PyTorch CUDA...
echo    Paquets : torch %TORCH_VERSION%, torchvision %TORCHVISION_VERSION% ^(plusieurs Go possibles^)
call :run_quiet "%PY_EXE%" -m pip install --no-warn-script-location --disable-pip-version-check --no-cache-dir --upgrade --force-reinstall --index-url "https://download.pytorch.org/whl/%CUDA_INDEX%" "torch==%TORCH_VERSION%" "torchvision==%TORCHVISION_VERSION%"
if %ERRORLEVEL% NEQ 0 (
    set "FAIL_REASON=Le moteur graphique PyTorch n'a pas pu etre mis a jour."
    set "FAIL_SOLUTION=Verifiez la connexion Internet et l'espace disque disponible, puis relancez le programme."
    goto :fail
)
call :show_done
call :show_step "2/3" "Mise a jour des fonctions de Lampyre"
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
call :show_step "3/3" "Verification finale des composants"
if not exist "%RUNTIME_DIR%\Lib\site-packages\torch\lib\torch_cuda.dll" (
    set "FAIL_REASON=Le moteur CUDA mis a jour n'est pas utilisable."
    set "FAIL_SOLUTION=Mettez a jour le pilote NVIDIA, redemarrez Windows, puis relancez Lampyre."
    goto :fail
)
call :show_done
goto :start_app

:download_file
rem Routine commune de telechargement. Elle affiche la taille estimee, utilise curl
rem quand il est disponible, puis PowerShell en repli.
setlocal
rem DL_LABEL decrit le fichier affiche dans la console pendant le telechargement.
set "DL_LABEL=%~1"
rem DL_URL contient l'adresse source du telechargement courant.
set "DL_URL=%~2"
rem DL_OUT contient le chemin local de destination du telechargement.
set "DL_OUT=%~3"
rem DL_FALLBACK est la taille affichee si le serveur ne fournit pas de Content-Length.
set "DL_FALLBACK=%~4"
echo    Telechargement : %DL_LABEL%

rem %%S represente la taille approximative calculee avant le telechargement.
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
    rem %%F represente le fichier telecharge afin d'afficher sa taille.
    for %%F in ("%DL_OUT%") do echo        Telecharge : %%~zF octets
)
endlocal & exit /b 0

:install_vc_redist
rem Le runtime VC++ x64 est requis par PyTorch. Le code 3010 signifie qu'un
rem redemarrage Windows a ete demande, mais l'installation a reussi.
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
rem VC_EXIT conserve le code de l'installateur Visual C++ ; 0 et 3010 sont valides.
set "VC_EXIT=%ERRORLEVEL%"
if not "%VC_EXIT%"=="0" if not "%VC_EXIT%"=="3010" (
    del /f /q "%VC_REDIST%" 2>nul
    endlocal & set "FAIL_REASON=L'installation du composant Microsoft Visual C++ a echoue." & set "FAIL_SOLUTION=Relancez Lancer_Lampyre.bat en tant qu'administrateur." & exit /b 1
)
del /f /q "%VC_REDIST%" 2>nul
endlocal & exit /b 0

:run_quiet
rem Execute une commande avec transfert continu de stdout/stderr vers la console et
rem le journal d'installation, tout en conservant son code de sortie.
setlocal
rem LAMPYRE_RUN_EXE contient l'executable a lancer par cette routine.
set "LAMPYRE_RUN_EXE=%~1"
rem LAMPYRE_RUN_ARGS accumule les arguments de LAMPYRE_RUN_EXE.
set "LAMPYRE_RUN_ARGS="
shift
:collect_run_args
rem %~1 represente a chaque iteration l'argument suivant de la commande lancee.
if "%~1"=="" goto :execute_quiet
set "LAMPYRE_RUN_ARGS=!LAMPYRE_RUN_ARGS! %1"
shift
goto :collect_run_args

:execute_quiet
powershell -NoProfile -ExecutionPolicy Bypass -Command "$psi=New-Object System.Diagnostics.ProcessStartInfo; $psi.FileName=$env:LAMPYRE_RUN_EXE; $psi.Arguments=$env:LAMPYRE_RUN_ARGS; $psi.UseShellExecute=$false; $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true; $process=New-Object System.Diagnostics.Process; $process.StartInfo=$psi; $stdoutHandler={ param($sender,$args); if ($args.Data) { Write-Host $args.Data; Add-Content -LiteralPath $env:SETUP_LOG $args.Data } }; $stderrHandler={ param($sender,$args); if ($args.Data) { Write-Host $args.Data; Add-Content -LiteralPath $env:SETUP_LOG $args.Data } }; Register-ObjectEvent -InputObject $process -EventName OutputDataReceived -Action $stdoutHandler | Out-Null; Register-ObjectEvent -InputObject $process -EventName ErrorDataReceived -Action $stderrHandler | Out-Null; try { $process.Start() | Out-Null; $process.BeginOutputReadLine(); $process.BeginErrorReadLine(); $process.WaitForExit(); exit $process.ExitCode } catch { $_ | Out-String | Add-Content -LiteralPath $env:SETUP_LOG; exit 1 }"
rem RUN_EXIT conserve le code de sortie de la commande avant la fin du contexte local.
set "RUN_EXIT=%ERRORLEVEL%"
endlocal & exit /b %RUN_EXIT%

:show_header
cls
echo =============================================================================
echo                              L A M P Y R E
echo                       Retouche photo par IA locale
echo                              Version %LAMPYRE_VERSION%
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
rem Concatene les fichiers de dependances actifs puis calcule leur empreinte.
rem La concatenation reproduit l'ordre utilise lors de l'installation par pip.
rem REQUIREMENTS_HASH contient le SHA-256 combine des fichiers de dependances.
set "REQUIREMENTS_HASH="
rem HASH_INPUT est le fichier temporaire concatene a hasher.
set "HASH_INPUT=%RUNTIME_DIR%\requirements.hash.tmp"
rem HASH_NEXT sert de destination temporaire pendant chaque concatenation binaire.
set "HASH_NEXT=%RUNTIME_DIR%\requirements.hash.next"
copy /b "%REQUIREMENTS_FILE%" "%HASH_INPUT%" >nul 2>&1
if %ERRORLEVEL% NEQ 0 goto :requirements_hash_error
if exist "%CONSTRAINTS_FILE%" (
    copy /b "%HASH_INPUT%"+"%CONSTRAINTS_FILE%" "%HASH_NEXT%" >nul 2>&1
    if !ERRORLEVEL! NEQ 0 goto :requirements_hash_error
    move /y "%HASH_NEXT%" "%HASH_INPUT%" >nul 2>&1
    if !ERRORLEVEL! NEQ 0 goto :requirements_hash_error
)
if exist "%TORCH_CONSTRAINTS_FILE%" (
    copy /b "%HASH_INPUT%"+"%TORCH_CONSTRAINTS_FILE%" "%HASH_NEXT%" >nul 2>&1
    if !ERRORLEVEL! NEQ 0 goto :requirements_hash_error
    move /y "%HASH_NEXT%" "%HASH_INPUT%" >nul 2>&1
    if !ERRORLEVEL! NEQ 0 goto :requirements_hash_error
)
call :read_file_hash "%HASH_INPUT%"
if %ERRORLEVEL% NEQ 0 goto :requirements_hash_error
set "REQUIREMENTS_HASH=%FILE_HASH%"
del /f /q "%HASH_INPUT%" "%HASH_NEXT%" >nul 2>&1
exit /b 0

:requirements_hash_error
rem En cas d'echec, les fichiers temporaires ne doivent pas rester dans runtime.
del /f /q "%HASH_INPUT%" "%HASH_NEXT%" >nul 2>&1
if not defined REQUIREMENTS_HASH (
    set "FAIL_REASON=Le fichier requirements.txt ne peut pas etre lu."
    set "FAIL_SOLUTION=Retablissez les fichiers de Lampyre, puis relancez le programme."
)
exit /b 1

:read_file_hash
rem certutil affiche le hash avec des espaces selon la version de Windows ;
rem les espaces sont retires afin de pouvoir le comparer au marqueur.
rem FILE_HASH contient le hash renvoye par certutil, puis sans espaces.
set "FILE_HASH="
rem %%H represente chaque ligne renvoyee par certutil ; seule la ligne de hash est retenue.
for /f "tokens=*" %%H in ('certutil -hashfile "%~1" SHA256 2^>nul ^| findstr /R /I "^[0-9A-F][0-9A-F]"') do (
    if not defined FILE_HASH set "FILE_HASH=%%H"
)
if not defined FILE_HASH exit /b 1
set "FILE_HASH=%FILE_HASH: =%"
exit /b 0

:fail
rem Point unique d'affichage des erreurs avec les journaux utiles au diagnostic.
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
rem Les lancements automatises peuvent desactiver la pause finale via l'environnement.
rem LAMPYRE_NO_PAUSE vaut 1 pour fermer sans attendre une touche.
echo.
if not "%LAMPYRE_NO_PAUSE%"=="1" pause
exit /b %EXIT_CODE%
