@echo off
setlocal
set "PATH=%MSYS2_ROOT%\ucrt64\bin;%PATH%"
set "VK_LAYER_PATH=%MSYS2_ROOT%\ucrt64\bin"

"%~dp0build\vulkan_and_game.exe" %*
endlocal
