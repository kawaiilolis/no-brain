@echo off
setlocal EnableExtensions

rem ---------------------------------------------------------------------------
rem Run the game. Same MSYS2 lookup as build.bat so that glfw3.dll and the
rem Vulkan loader can be found; when MSYS2 is missing the script still tries to
rem run and lets Windows report a missing DLL.
rem ---------------------------------------------------------------------------

if not exist "%~dp0build\vulkan_and_game.exe" (
    echo build\vulkan_and_game.exe not found - run build.bat first.
    exit /b 1
)

set "MSYS2_FOUND="

if defined MSYS2_ROOT call :try_root "%MSYS2_ROOT%"
if not defined MSYS2_FOUND call :try_root "%ProgramFiles%\MSYS2"
if not defined MSYS2_FOUND call :try_root "%ProgramFiles(x86)%\MSYS2"
if not defined MSYS2_FOUND call :try_root "%LOCALAPPDATA%\MSYS2"
if not defined MSYS2_FOUND call :try_root "C:\msys64"
if not defined MSYS2_FOUND call :try_root "C:\msys2"
if not defined MSYS2_FOUND call :try_root "D:\msys64"
if not defined MSYS2_FOUND call :try_root "E:\msys64"
if not defined MSYS2_FOUND call :try_root "C:\tools\msys64"
if not defined MSYS2_FOUND call :try_root "C:\tools\msys2"
if not defined MSYS2_FOUND for /d %%D in (C:\msys* D:\msys* E:\msys*) do call :try_root "%%~D"

if defined MSYS2_FOUND (
    set "PATH=%MSYS2_FOUND%\ucrt64\bin;%PATH%"
    set "VK_LAYER_PATH=%MSYS2_FOUND%\ucrt64\bin"
) else (
    echo Warning: MSYS2 not found - relying on glfw3.dll / Vulkan being on PATH.
)

"%~dp0build\vulkan_and_game.exe" %*
set "EXITCODE=%ERRORLEVEL%"

endlocal & exit /b %EXITCODE%

rem ---------------------------------------------------------------------------
:try_root
if "%~1"=="" exit /b 0
if exist "%~1\ucrt64\bin\g++.exe" set "MSYS2_FOUND=%~1"
exit /b 0
