@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

set "IMAGE_NAME=lampyre:local"
set "CONTAINER_NAME=lampyre"
set "HOST_PORT=38888"
if defined LAMPYRE_DOCKER_PORT set "HOST_PORT=%LAMPYRE_DOCKER_PORT%"
set "DATA_DIR=%~dp0data"
set "TORCH_CUDA_INDEX=cu124"
set "TORCH_VERSION=2.6.0"
set "TORCHVISION_VERSION=0.21.0"
set "HF_OFFLINE_ARGS="
set "CREDENTIALS_FILE=%DATA_DIR%\caddy-credentials.json"
set "PUBLIC_URL_FILE=%DATA_DIR%\public-url.txt"

echo ============================================================================
echo                    L A M P Y R E - D O C K E R
echo ============================================================================
echo.
echo [1/4] Verification de Docker Desktop...
where docker.exe >nul 2>&1
if errorlevel 1 (
    echo [ERREUR] Docker Desktop n'est pas installe ou n'est pas dans le PATH.
    echo Installez Docker Desktop avec le backend WSL 2, puis relancez ce fichier.
    call :finish 1
    exit /b 1
)

echo [OK] Commande Docker disponible.

echo [2/4] Detection du GPU NVIDIA...
for /f "tokens=1 delims=." %%C in ('nvidia-smi --query-gpu=compute_cap --format=csv^,noheader 2^>nul') do (
    if not defined GPU_CAP_MAJOR set "GPU_CAP_MAJOR=%%C"
)
if defined GPU_CAP_MAJOR if !GPU_CAP_MAJOR! GEQ 10 (
    set "TORCH_CUDA_INDEX=cu128"
    set "TORCH_VERSION=2.7.1"
    set "TORCHVISION_VERSION=0.22.1"
)

if not exist "%DATA_DIR%" mkdir "%DATA_DIR%"

echo [3/4] Verification des modeles persistants...
if exist "%DATA_DIR%\models\Fibo-2.0-edit-turbo\model_index.json" (
    if exist "%DATA_DIR%\models\Fibo-2.0-edit-turbo\text_encoder\model.safetensors" (
        set "HF_OFFLINE_ARGS=-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1"
        echo [MODELES] FIBO local detecte : reutilisation directe depuis "%DATA_DIR%\models".
        echo [MODELES] Les telechargements Hugging Face sont desactives dans le conteneur.
    )
)
if not defined HF_OFFLINE_ARGS (
    echo [MODELES] Aucun modele FIBO local complet detecte : le service pourra le telecharger.
)

echo.
echo [SECURITE] Chargement des identifiants depuis Mes documents\lampyre.conf...
echo Si le fichier est absent, les identifiants seront demandes puis enregistres.
echo La copie temporaire est consommee par le conteneur puis supprimee du disque.
del /f /q "%PUBLIC_URL_FILE%" >nul 2>&1
del /f /q "%CREDENTIALS_FILE%" >nul 2>&1
if defined LAMPYRE_CONFIG_FILE (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\create_docker_credentials.ps1" -OutputFile "%CREDENTIALS_FILE%" -ConfigFile "%LAMPYRE_CONFIG_FILE%"
) else (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\create_docker_credentials.ps1" -OutputFile "%CREDENTIALS_FILE%"
)
if errorlevel 1 (
    echo [ERREUR] Impossible de creer les identifiants Caddy.
    call :finish 1
    exit /b 1
)

echo.
echo [4/4] Construction et demarrage de l'image...
echo [IMAGE] PyTorch %TORCH_VERSION% (%TORCH_CUDA_INDEX%). Le premier build peut etre long.
docker.exe inspect "%CONTAINER_NAME%" >nul 2>&1
if not errorlevel 1 (
    echo [CONTENEUR] Arret de l'ancien conteneur avant mise a jour...
    docker.exe stop -t 15 "%CONTAINER_NAME%" >nul 2>&1
    docker.exe rm -f "%CONTAINER_NAME%" >nul 2>&1
    for /l %%R in (1,1,12) do (
        docker.exe inspect "%CONTAINER_NAME%" >nul 2>&1
        if errorlevel 1 goto :container_ready_for_build
        powershell.exe -NoProfile -Command "Start-Sleep -Seconds 5"
        docker.exe rm -f "%CONTAINER_NAME%" >nul 2>&1
    )
    echo [ERREUR] L'ancien conteneur reste verrouille par Docker.
    call :finish 1
    exit /b 1
)

:container_ready_for_build
docker.exe image inspect "%IMAGE_NAME%" >nul 2>&1
if errorlevel 1 (
    goto :build_image
)
if "%LAMPYRE_DOCKER_FORCE_BUILD%"=="1" goto :build_image
echo [IMAGE] Image existante reutilisee. Aucun rechargement PyTorch/CUDA.
goto :run_container

:build_image
echo [IMAGE] Construction necessaire...
docker.exe build ^
    --progress=plain ^
    --load ^
    --provenance=false ^
    --sbom=false ^
    --build-arg TORCH_CUDA_INDEX=%TORCH_CUDA_INDEX% ^
    --build-arg TORCH_VERSION=%TORCH_VERSION% ^
    --build-arg TORCHVISION_VERSION=%TORCHVISION_VERSION% ^
    -t %IMAGE_NAME% .
if errorlevel 1 (
    echo [ERREUR] La construction de l'image Docker a echoue.
    call :finish 1
    exit /b 1
)
docker.exe image inspect "%IMAGE_NAME%" >nul 2>&1
if errorlevel 1 (
    echo [ERREUR] L'image %IMAGE_NAME% a ete construite mais n'est pas chargee dans Docker.
    call :finish 1
    exit /b 1
)

:run_container
echo.
echo Demarrage du conteneur avec acces au GPU NVIDIA...
docker.exe run -d ^
    --name "%CONTAINER_NAME%" ^
    --gpus all ^
    --restart unless-stopped ^
    --mount "type=bind,source=%DATA_DIR%,target=/app/data" ^
    %HF_OFFLINE_ARGS% ^
    "%IMAGE_NAME%"
if errorlevel 1 (
    echo [ERREUR] Le conteneur n'a pas pu demarrer.
    echo Verifiez que le GPU NVIDIA est active dans Docker Desktop et WSL 2.
    call :finish 1
    exit /b 1
)

echo.
echo [ATTENTE] Publication Cloudflare et propagation DNS ^(maximum 5 minutes^)...
for /l %%I in (1,1,60) do (
    if exist "%PUBLIC_URL_FILE%" (
        for /f "usebackq delims=" %%U in ("%PUBLIC_URL_FILE%") do set "PUBLIC_URL=%%U"
        goto :published
    )
    powershell.exe -NoProfile -Command "Start-Sleep -Seconds 5"
)
echo [ERREUR] Cloudflare n'a pas publie d'URL dans le delai imparti.
echo Consultez : docker.exe logs -f %CONTAINER_NAME%
call :finish 1
exit /b 1

:published
echo.
echo Lampyre est publie sur :
echo %PUBLIC_URL%
echo Les modeles, la configuration et les journaux restent dans "%DATA_DIR%".
echo Pour consulter les logs : docker.exe logs -f %CONTAINER_NAME%
start "" "%PUBLIC_URL%"
if /i "%LAMPYRE_NO_PAUSE%"=="1" (
    echo [DETACHE] Le conteneur restera actif apres la fermeture de cette fenetre.
    call :finish 0
    exit /b 0
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\watch_docker_container.ps1" -ContainerName "%CONTAINER_NAME%"
if errorlevel 1 (
    echo [ERREUR] La surveillance du conteneur Docker a echoue.
    echo Le conteneur est peut-etre encore actif : docker.exe ps -a
    call :finish 1
    exit /b 1
)
call :finish 0
exit /b 0

:finish
echo.
if "%~1"=="0" (
    echo Lancement termine avec succes.
) else (
    echo Lancement termine avec une erreur.
)
if /i not "%LAMPYRE_NO_PAUSE%"=="1" (
    pause
)
exit /b %~1
