@echo off
setlocal
set "PATH=%MSYS2_ROOT%\ucrt64\bin;%MSYS2_ROOT%\usr\bin;%PATH%"
set "VK_LAYER_PATH=%MSYS2_ROOT%\ucrt64\bin"

cmake -S "%~dp0." -B "%~dp0build" -G Ninja ^
      -DCMAKE_BUILD_TYPE=Debug ^
      -DCMAKE_PREFIX_PATH=${MSYS2_ROOT}/ucrt64
if errorlevel 1 exit /b 1

cmake --build "%~dp0build"
if errorlevel 1 exit /b 1

echo.
echo Build OK: %~dp0build\vulkan_and_game.exe
endlocal
