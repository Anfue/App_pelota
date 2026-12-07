@echo off
cd /d "%~dp0"
if not exist models\best.pt (echo Falta models\best.pt & pause & exit /b 1)
python -m PyInstaller --noconfirm --onedir --console --name APP_PELOTA --paths web --add-data "web/templates;web/templates" --add-data "web/static;web/static" --collect-all ultralytics --collect-all imageio_ffmpeg --collect-all google.genai --hidden-import web.app --hidden-import ai_match_analyzer.event_detector_v4_2 desktop_bundle.py
if errorlevel 1 (echo Error de compilacion & pause & exit /b 1)
mkdir dist\APP_PELOTA\models 2>nul
copy /Y models\best.pt dist\APP_PELOTA\models\best.pt || exit /b 1
copy /Y Manual_Gemini_APP_PELOTA.pdf dist\APP_PELOTA\ || exit /b 1
echo Compilacion terminada. Prueba dist\APP_PELOTA\APP_PELOTA.exe
pause
