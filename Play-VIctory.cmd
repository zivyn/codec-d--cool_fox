@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Play-VIctory.cmd [game folder] [pareto-residency]   starts the game
rem Play-VIctory.cmd get-dlss [game folder]             fetches NVIDIA's DLSS files (README, "DLSS")
rem The game folder is your own dump: an argument (or drag the folder onto this file), else VICTORY_GAME_DIR, else asked.
rem Every file this makes goes into one folder, victory-data, beside the game's folder (so on the game's drive):
rem cache, data (saves, crashes.log), home (DLSS), logs, temp. Nothing goes to your user profile or %TEMP%.
rem VICTORY_CACHE_DIR, VICTORY_DATA_DIR and VICTORY_HOME put one of them elsewhere. Nothing else needs setting.
set "mode=play"
set "game=%~1"
if /i "%~1"=="get-dlss" set "mode=dlss"
if /i "%~1"=="get-dlss" set "game=%~2"
if /i "%~1"=="pareto-residency" set "game=%~2"
if /i "%game%"=="pareto-residency" set "game="
set "double="
echo %cmdcmdline% | find /i "/c" >nul && set "double=1"

if not defined game set "game=%VICTORY_GAME_DIR%"
if defined game goto have_game
echo.
echo Which folder is your copy of the game (the dump with the game's .exe in it)?
echo You can also drag that folder onto Play-VIctory.cmd, or give it as an argument.
set /p "game=Folder: "
:have_game
if not defined game goto no_game
set "game=%game:"=%"
if not defined game goto no_game
for %%I in ("%game%") do set "game=%%~fI"
if "%game:~-1%"=="\" if not "%game:~-2%"==":\" set "game=%game:~0,-1%"
set "attr="
for %%I in ("%game%") do set "attr=%%~aI"
if not defined attr goto bad_game
if not "%attr:~0,1%"=="d" goto bad_game

rem Where the files go: <game folder>\..\victory-data (the game's drive). What you set yourself stays.
for %%I in ("%game%") do set "vroot=%%~dpIvictory-data"
set "VICTORY_GAME_DIR=%game%"
set "named_cache=%VICTORY_CACHE_DIR%"
if not defined VICTORY_CACHE_DIR set "VICTORY_CACHE_DIR=%vroot%\cache"
if not defined VICTORY_DATA_DIR set "VICTORY_DATA_DIR=%vroot%\data"
if not defined VICTORY_HOME if not defined named_cache set "VICTORY_HOME=%vroot%\home"
if /i "%mode%"=="dlss" goto get_dlss

rem The title is the executable of the folder: VICTORY_GAME_EXE names it, else the largest .exe there.
if not defined VICTORY_GAME_EXE for /f "delims=" %%f in ('dir /b /a-d /o-s "%game%\*.exe" 2^>nul') do if not defined VICTORY_GAME_EXE set "VICTORY_GAME_EXE=%%f"
if not defined VICTORY_GAME_EXE goto no_exe
if not exist "%game%\%VICTORY_GAME_EXE%" goto no_exe
set "runner=%~dp0victory-3d-rtx-pareto-residency.exe"
if not exist "%runner%" set "runner=%~dp0victory.exe"
if not exist "%runner%" set "runner=%~dp0target\release\victory.exe"
if not exist "%runner%" goto no_runner

rem Temporary files of this run (and of what it starts) go to the data folder too, not to %TEMP% on the system drive.
set "TEMP=%vroot%\temp"
set "TMP=%vroot%\temp"
if not exist "%TEMP%\" mkdir "%TEMP%" 2>nul
echo.
echo Game    : %game%\%VICTORY_GAME_EXE%
echo Cache   : %VICTORY_CACHE_DIR%
echo Data    : %VICTORY_DATA_DIR%   (saves, crashes.log)
if defined VICTORY_HOME echo DLSS    : %VICTORY_HOME%
echo Temp    : %TEMP%
echo Nothing is written to your user profile. The first start compiles shaders and takes a while: the progress is in the window title.
echo.

rem NVIDIA's DLSS upscaler runs by default on a GeForce RTX once NVIDIA's files are in place (README, "DLSS"). They are
rem looked for in VICTORY_HOME, else beside the folder of VICTORY_CACHE_DIR: never in your user profile. Without them the
rem title's own upscaler runs. Here, once, if they are missing and you are on a GeForce RTX, you are asked whether to fetch
rem them from NVIDIA; "Play-VIctory.cmd get-dlss" fetches them without asking; VICTORY_DLSS=0 turns DLSS off and stops the
rem question. (PowerShell is started only when there is something to ask: it keeps a few files of its own in the profile.)
if defined VICTORY_STREAMLINE_DIR goto dlss_done
if /i "%VICTORY_DLSS%"=="0" goto dlss_done
set "dlss_home=%VICTORY_HOME%"
if not defined dlss_home for %%I in ("%VICTORY_CACHE_DIR%") do set "dlss_home=%%~dpIvictory-home"
if exist "%dlss_home%\nvidia-sdk\Streamline\bin\x64\sl.interposer.dll" goto dlss_done
if exist "%dlss_home%\dlss-declined.txt" goto dlss_done
set "dlss_ps=%~dp0get-nvidia-dlss.ps1"
if not exist "%dlss_ps%" set "dlss_ps=%~dp0scripts\get-nvidia-dlss.ps1"
if not exist "%dlss_ps%" goto dlss_done
for %%R in ("%runner%") do set "exe_dir=%%~dpR"
powershell -NoProfile -ExecutionPolicy Bypass -File "%dlss_ps%" -Ask -ExeDir "%exe_dir%."
:dlss_done

rem The settings the title is played with are built into the executable (README, "Run"): nothing to set here
rem but where your files are and how much is logged.
if not defined VICTORY_LOG if not defined RUST_LOG set "VICTORY_LOG=warn"
"%runner%" run "%game%\%VICTORY_GAME_EXE%" --console series-s --execute
set "code=%errorlevel%"
if not "%code%"=="0" if defined double pause
exit /b %code%

:get_dlss
set "dlss_ps=%~dp0get-nvidia-dlss.ps1"
if not exist "%dlss_ps%" set "dlss_ps=%~dp0scripts\get-nvidia-dlss.ps1"
if not exist "%dlss_ps%" echo get-nvidia-dlss.ps1 is not next to this file. 1>&2
if not exist "%dlss_ps%" goto fail
set "exe_dir=%~dp0"
if not exist "%~dp0victory.exe" if not exist "%~dp0victory-3d-rtx-pareto-residency.exe" if exist "%~dp0target\release\victory.exe" set "exe_dir=%~dp0target\release\"
if defined VICTORY_HOME if defined VICTORY_HOME echo DLSS files go to: %VICTORY_HOME%
powershell -NoProfile -ExecutionPolicy Bypass -File "%dlss_ps%" -Yes -ExeDir "%exe_dir%."
set "code=%errorlevel%"
if defined double pause
exit /b %code%

:no_game
echo No game folder given. Use: Play-VIctory.cmd "D:\Games\MyDump"   (or set VICTORY_GAME_DIR) 1>&2
goto fail
:bad_game
echo That is not a folder: "%game%" 1>&2
goto fail
:no_exe
echo No game .exe in "%game%": give the folder of your own dump, or set VICTORY_GAME_EXE to the game's file name. 1>&2
goto fail
:no_runner
echo victory.exe is not next to this file: extract the whole Windows release into one folder. 1>&2
goto fail
:fail
if defined double pause
exit /b 2
