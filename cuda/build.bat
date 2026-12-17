@echo off
setlocal
cd /d "%~dp0"
rem Build llm-lab CUDA C++ edition.
rem CUDA 13 officially supports up to VS 2022; this machine has VS 18 BuildTools,
rem so -allow-unsupported-compiler is required to bypass the host compiler check.
set VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat
if not exist "%VCVARS%" (
    echo [ERROR] vcvars64.bat not found
    exit /b 1
)
call "%VCVARS%" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] vcvars64 failed
    exit /b 1
)
if not exist build mkdir build
set SRC=src\main.cpp src\ops.cu src\corpus.cpp src\lstm.cu src\gpt.cu src\trainer.cu src\checkpoint.cpp src\bpe.cpp
nvcc -std=c++17 -O2 -arch=sm_120 -allow-unsupported-compiler -diag-suppress 192 -Xcompiler /utf-8 -Xcompiler /EHsc -Xcompiler /wd4129 -o build\llm_cuda.exe %SRC%
if errorlevel 1 (
    echo [ERROR] nvcc failed
    exit /b 1
)
echo [OK] build\llm_cuda.exe

rem Build the native Win32 GUI after the CUDA CLI succeeds.
cl /nologo /std:c++17 /O2 /EHsc /utf-8 /DUNICODE /D_UNICODE /W4 /Fo:build\gui.obj /Fe:build\llm_cuda_gui.exe src\gui.cpp /link /SUBSYSTEM:WINDOWS comctl32.lib comdlg32.lib user32.lib gdi32.lib
if errorlevel 1 (
    echo [ERROR] cl failed for GUI
    exit /b 1
)
echo [OK] build\llm_cuda_gui.exe
