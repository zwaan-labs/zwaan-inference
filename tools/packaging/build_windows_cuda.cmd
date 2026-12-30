@echo off
setlocal enabledelayedexpansion
REM Single authoritative Windows x86_64 CUDA/native build + ABI verification script.
REM Invoked identically by windows-ci.yml (dry-run) and release-windows.yml (release).
REM Args:
REM   %1 = mode ("substrate-cold" | "substrate-warm" | "native" | "cold" | "warm")
REM        substrate-cold / substrate-warm compile/stage ggml-cuda.dll only (no native, no Rust)
REM        native builds zwaan_native_*.dll and runs 47-export/C99/Win32 checks only (no Rust)
REM        cold / warm run full sequence for manual local use (Rust skipped if ZWAAN_SKIP_RUST_BUILD=1)
REM   %2 = vcvars64.bat path
REM   %3 = CUDA_PATH (e.g. "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8")
REM Env:
REM   CUDA_ARCHITECTURES (e.g. "75-virtual;80-virtual;86-real;89-real") — read from env
REM   so cmd.exe never splits on semicolons.

set "MODE=%~1"
set "VCVARS=%~2"
set "CUDA_PATH=%~3"
set "CUDA_ARCHS=%CUDA_ARCHITECTURES%"
set "SUB_ONLY=0"

if "%MODE%"=="" (echo ERROR: mode arg missing & exit /b 1)
if "%VCVARS%"=="" (echo ERROR: vcvars arg missing & exit /b 1)

call "%VCVARS%" || exit /b 1
if not defined VCToolsVersion (echo ERROR: VCToolsVersion not set by vcvars64.bat & exit /b 1)
echo ACTIVATED_MSVC=%VCToolsVersion%

if not "%CUDA_PATH%"=="" (
  set "PATH=%CUDA_PATH%\bin;%PATH%"
)

if /I "%MODE%"=="substrate-warm" (set "SUB_ONLY=1" & goto :do_warm)
if /I "%MODE%"=="substrate-cold" (set "SUB_ONLY=1" & goto :do_cold)
if /I "%MODE%"=="native" goto :do_native
if /I "%MODE%"=="warm" goto :do_warm
if /I "%MODE%"=="cold" goto :do_cold
echo ERROR: invalid mode '%MODE%' (expected substrate-cold, substrate-warm, native, cold, or warm)
exit /b 1

:do_warm
cmake -S engine\cmake\ggml_substrate -B build-ggml -G Ninja ^
  -DZWAAN_GGML_SRC_DIR="%CD%\ggml-substrate\ggml" ^
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON ^
  -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=ON ^
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF || goto :fail
cmake --build build-ggml || goto :fail
copy /Y ".cuda-win-cache\ggml-cuda.dll" "build-ggml\bin\ggml-cuda.dll" || goto :fail
if "%SUB_ONLY%"=="1" exit /b 0
goto :do_native

:do_cold
if "%CUDA_ARCHS%"=="" (echo ERROR: CUDA_ARCHS arg missing for cold build & goto :fail)
if not exist "%CUDA_PATH%\bin\nvcc.exe" (echo ERROR: nvcc.exe not found at %CUDA_PATH%\bin\nvcc.exe & goto :fail)
if not exist "%CUDA_PATH%\include\nvml.h" (echo ERROR: nvml.h not found at %CUDA_PATH%\include\nvml.h & goto :fail)
cmake -S engine\cmake\ggml_substrate -B build-ggml -G Ninja ^
  -DZWAAN_GGML_SRC_DIR="%CD%\ggml-substrate\ggml" ^
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON ^
  -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=ON ^
  -DGGML_CUDA=ON -DGGML_CUDA_COMPRESSION_MODE=size ^
  -DCMAKE_CUDA_ARCHITECTURES="%CUDA_ARCHS%" ^
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF || goto :fail
cmake --build build-ggml || goto :fail
if not exist "build-ggml\bin\ggml-cuda.dll" (echo ERROR: build-ggml\bin\ggml-cuda.dll was not produced & goto :fail)
if "%SUB_ONLY%"=="1" exit /b 0

:do_native
cmake -S engine -B build-native -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DZWAAN_BUILD_REFERENCE=OFF -DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF ^
  -DZWAAN_GGML_INCLUDE_DIR="%CD%\ggml-substrate\ggml\include" ^
  -DZWAAN_GGML_LIB_DIR="%CD%\build-ggml\bin" ^
  -DZWAAN_OUTPUT_DIR="%CD%\build-native\out" || goto :fail
cmake --build build-native || goto :fail

dumpbin /exports build-native\out\zwaan_native_engine.dll > build-native\exports.txt || goto :fail
python -c "import re, pathlib; txt=pathlib.Path('build-native/exports.txt').read_text(); syms=sorted(set(re.findall(r'^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(zwaan_[a-z0-9_]+)\s*$', txt, re.M))); print('Exported zwaan_* symbols:', len(syms)); assert len(syms)==47, syms" || goto :fail

dumpbin /exports build-native\out\zwaan_native_ext.dll > build-native\ext_exports.txt || goto :fail
python -c "import re, pathlib; txt=pathlib.Path('build-native/ext_exports.txt').read_text(); syms=sorted(set(re.findall(r'^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(zwaan_[a-z0-9_]+)\s*$', txt, re.M))); print('Exported ext zwaan_* symbols:', len(syms)); assert len(syms)==57, syms" || goto :fail

cl /nologo /W4 /WX /TC /Iinclude tests\cpp\test_zwaan_c99_abi.c /Fe:build-native\test_zwaan_c99_abi.exe /Fo:build-native\test_zwaan_c99_abi.obj || goto :fail
cl /nologo /W4 /WX /TC /Iinclude tests\cpp\test_zwaan_ext_c99_abi.c /Fe:build-native\test_zwaan_ext_c99_abi.exe /Fo:build-native\test_zwaan_ext_c99_abi.obj || goto :fail
set "ZWAAN_BACKEND_DIR=%CD%\build-ggml\bin"
set "PATH=%CD%\build-native\out;%CD%\build-ggml\bin;%PATH%"
build-native\test_zwaan_c99_abi.exe build-native\out\zwaan_native_engine.dll || goto :fail
build-native\test_zwaan_ext_c99_abi.exe build-native\out\zwaan_native_ext.dll || goto :fail

cl /nologo /std:c++17 /EHsc /W4 /WX /utf-8 /DWIN32_LEAN_AND_MEAN /DNOMINMAX /Iengine\include_internal tests\cpp\test_win32_platform.cpp /Fe:build-native\test_win32_platform.exe /Fo:build-native\test_win32_platform.obj || goto :fail
build-native\test_win32_platform.exe || goto :fail
if /I "%MODE%"=="native" exit /b 0

if /I not "%ZWAAN_SKIP_RUST_BUILD%"=="1" (
  cargo build --manifest-path rust\Cargo.toml --release --bins || goto :fail
) else (
  echo SKIP_RUST_BUILD=1 ^(reusing verified artifact in downstream packaging job^)
)
exit /b 0

:fail
echo ERROR: build_windows_cuda.cmd failed
exit /b 1
