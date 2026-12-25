@echo off
setlocal EnableExtensions

rem ---------------------------------------------------------------------------
rem Build vulkan_and_game.
rem
rem Toolchain lookup, in order:
rem   1. %MSYS2_ROOT% if it points at a real MSYS2 install
rem   2. the usual MSYS2 install locations (Program Files, LOCALAPPDATA,
rem      C:\msys64, D:\msys64, E:\msys64, C:\tools\msys64, ...)
rem   3. whatever CMake + compiler is already on PATH (MSVC, MinGW, ...)
rem Only when none of those work does it give up, and then it says how to fix it.
rem ---------------------------------------------------------------------------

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

if defined MSYS2_FOUND goto :have_msys2
set "PREFIX_ARG="
echo MSYS2 not found - using the CMake toolchain already on PATH.
goto :toolchain_checked

:have_msys2
set "PATH=%MSYS2_FOUND%\ucrt64\bin;%MSYS2_FOUND%\usr\bin;%PATH%"
set "VK_LAYER_PATH=%MSYS2_FOUND%\ucrt64\bin"
set "PREFIX_ARG=-DCMAKE_PREFIX_PATH="%MSYS2_FOUND%/ucrt64""
echo Using MSYS2: %MSYS2_FOUND%

:toolchain_checked
where cmake >nul 2>&1
if errorlevel 1 goto :no_cmake
where ninja >nul 2>&1
if errorlevel 1 goto :no_ninja

cmake -S "%~dp0." -B "%~dp0build" -G Ninja -DCMAKE_BUILD_TYPE=Debug %PREFIX_ARG%
if errorlevel 1 goto :configure_failed

cmake --build "%~dp0build"
if errorlevel 1 goto :build_failed

echo.
echo Build OK: %~dp0build\vulkan_and_game.exe
endlocal
exit /b 0

rem ---------------------------------------------------------------------------
:no_cmake
echo.
if defined MSYS2_FOUND goto :no_cmake_with_msys2
echo ERROR: cmake was not found on PATH and no MSYS2 install was detected.
echo.
echo Option A - install MSYS2 from https://www.msys2.org, open "MSYS2 UCRT64"
echo and run:
echo   pacman -S --needed mingw-w64-ucrt-x86_64-toolchain mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-shaderc mingw-w64-ucrt-x86_64-vulkan-headers mingw-w64-ucrt-x86_64-vulkan mingw-w64-ucrt-x86_64-glfw
echo If MSYS2 is not in C:\msys64 or D:\msys64, point MSYS2_ROOT at it:
echo   setx MSYS2_ROOT "D:\my-msys64"
echo.
echo Option B - use any CMake + Ninja + C++20 toolchain already on PATH
echo   (Visual Studio, standalone MinGW, ...); Vulkan and GLFW then have to be
echo   discoverable by CMake. See README.md, section "Ghi chu khi chuyen sang
echo   Visual Studio 2022".
goto :no_cmake_end

:no_cmake_with_msys2
echo ERROR: cmake was not found, although MSYS2 was detected at %MSYS2_FOUND%.
echo   The cmake package is missing from that MSYS2. Open "MSYS2 UCRT64" and run:
echo     pacman -S --needed mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja
:no_cmake_end
echo.
exit /b 1

:no_ninja
echo.
if defined MSYS2_FOUND goto :no_ninja_with_msys2
echo ERROR: ninja was not found on PATH.
echo   Install Ninja, or configure with another generator:  cmake -S . -B build
goto :no_ninja_end

:no_ninja_with_msys2
echo ERROR: ninja was not found, although MSYS2 was detected at %MSYS2_FOUND%.
echo   Open "MSYS2 UCRT64" and run:
echo     pacman -S --needed mingw-w64-ucrt-x86_64-ninja
:no_ninja_end
echo.
exit /b 1

:configure_failed
echo.
echo CMake configure failed - see the messages above. Common fixes:
echo.
echo   Could NOT find Vulkan
echo       pacman -S --needed mingw-w64-ucrt-x86_64-vulkan mingw-w64-ucrt-x86_64-vulkan-headers
echo       Building only needs the loader + headers, a GPU is required to run, not to build.
echo       Alternatively install the Vulkan SDK from LunarG and set VULKAN_SDK.
echo.
echo   Could NOT find glfw3 / glfw3_DIR
echo       pacman -S --needed mingw-w64-ucrt-x86_64-glfw
echo.
echo   glslc not found
echo       pacman -S --needed mingw-w64-ucrt-x86_64-shaderc
echo.
exit /b 1

:build_failed
echo.
echo Build failed - see the messages above.
exit /b 1

rem ---------------------------------------------------------------------------
:try_root
if "%~1"=="" exit /b 0
if exist "%~1\ucrt64\bin\g++.exe" set "MSYS2_FOUND=%~1"
exit /b 0
