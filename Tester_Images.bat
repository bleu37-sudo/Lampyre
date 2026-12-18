@echo off
rem Lance la retouche reelle des images libres sur la carte de la machine et les cartes simulees.
rem Les arguments supplementaires sont transmis au script (ex. --configs rtx3060_simulee).
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
runtime\python.exe scripts\check_images.py --images "%USERPROFILE%\Downloads\Images_libres" %*
pause
