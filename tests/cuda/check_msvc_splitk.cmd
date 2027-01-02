@echo off
rem Run from a Visual Studio x64 developer prompt with nvcc on PATH.
rem Compile the real nested split-K dispatch to catch MSVC constant-expression failures.
setlocal
set "root=%~dp0..\.."
set "obj=%TEMP%\ftq-splitk-%RANDOM%-%RANDOM%.obj"
nvcc -std=c++17 -arch=sm_86 -I"%root%\include" -I"%root%\src" -I"%root%\src\core" -c "%root%\src\cuda\ftq_cuda_splitk.cu" -o "%obj%"
set "rc=%errorlevel%"
if exist "%obj%" del "%obj%"
exit /b %rc%
