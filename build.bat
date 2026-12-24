@echo off
setlocal
if not defined MSYS2_ROOT call :detect_msys2
if not defined MSYS2_ROOT (
    echo MSYS2 not found. Set MSYS2_ROOT to your MSYS2 install directory.
    exit /b 1
)
set "PATH=%MSYS2_ROOT%\ucrt64\bin;%MSYS2_ROOT%\usr\bin;%PATH%"
set "VK_LAYER_PATH=%MSYS2_ROOT%\ucrt64\bin"

cmake -S "%~dp0." -B "%~dp0build" -G Ninja ^
      -DCMAKE_BUILD_TYPE=Debug ^
      -DCMAKE_PREFIX_PATH="%MSYS2_ROOT%/ucrt64"
if errorlevel 1 exit /b 1

cmake --build "%~dp0build"
if errorlevel 1 exit /b 1

echo.
echo Build OK: %~dp0build\vulkan_and_game.exe
endlocal
exit /b

:detect_msys2
for /d %%D in (C:\msys* D:\msys*) do (
    if exist "%%~D\ucrt64\bin\glfw3.dll" set "MSYS2_ROOT=%%~D"
)
exit /b
