@echo off
REM ===================================================================
REM pydeax verification runner (Windows)
REM Runs all 4 verification layers + agreement matrix report.
REM Usage:  scripts\verify.bat [layer]
REM   layer: 1, 2, 3, 4, all (default), quick, agreement
REM ===================================================================

setlocal enabledelayedexpansion

set LAYER=%1
if "%LAYER%"=="" set LAYER=all

cd /d "%~dp0\.."

echo.
echo ====================================================================
echo  pydeax verification harness
echo ====================================================================
echo.

if "%LAYER%"=="quick" goto quick
if "%LAYER%"=="1" goto v1
if "%LAYER%"=="2" goto v2
if "%LAYER%"=="3" goto v3
if "%LAYER%"=="4" goto v4
if "%LAYER%"=="agreement" goto agreement
if "%LAYER%"=="all" goto all
echo Unknown layer: %LAYER%
echo Valid layers: 1, 2, 3, 4, all, quick, agreement
exit /b 2

:quick
echo --- QUICK CHECK (V4 paper replication, ~5s) ---
python -m pytest tests/test_published_values.py -v --tb=short
goto end

:v1
echo --- V1: Golden baselines (~30s) ---
python -m pytest tests/test_baseline_matrix.py -q --tb=line
goto end

:v2
echo --- V2: Mathematical invariants (~30s) ---
python -m pytest tests/test_invariants.py -q --tb=line
goto end

:v3
echo --- V3a: Generating scipy/HiGHS reference baselines ---
python cross_validation/independent_solver.py
echo.
echo --- V3b: Cross-validation pydeax vs scipy (~10s) ---
python -m pytest tests/test_cross_validation.py -q --tb=line
echo.
echo --- V3c: Multi-solver consistency (~15s) ---
python -m pytest tests/test_multi_solver.py -q --tb=line
goto end

:v4
echo --- V4: Published-paper replication (~5s) ---
python -m pytest tests/test_published_values.py -v --tb=short
goto end

:agreement
echo --- Generating consolidated agreement matrix ---
python cross_validation/independent_solver.py
python cross_validation/agreement_report.py
echo.
echo Open this file in your browser:
echo   cross_validation\agreement_matrix.html
goto end

:all
echo --- V4: Published-paper replication ---
python -m pytest tests/test_published_values.py -v --tb=short
if errorlevel 1 goto failed
echo.
echo --- V2: Mathematical invariants ---
python -m pytest tests/test_invariants.py -q --tb=line
if errorlevel 1 goto failed
echo.
echo --- V3a: Generating scipy reference ---
python cross_validation/independent_solver.py
echo.
echo --- V3b: Multi-solver consistency ---
python -m pytest tests/test_multi_solver.py -q --tb=line
if errorlevel 1 goto failed
echo.
echo --- V3c: Cross-validation vs scipy ---
python -m pytest tests/test_cross_validation.py -q --tb=line
if errorlevel 1 goto failed
echo.
echo --- V1: Golden baselines (slowest) ---
python -m pytest tests/test_baseline_matrix.py -q --tb=line
if errorlevel 1 goto failed
echo.
echo --- Agreement matrix ---
python cross_validation/agreement_report.py
echo.
echo ====================================================================
echo  ALL FOUR VERIFICATION LAYERS PASSED
echo ====================================================================
echo  Open cross_validation\agreement_matrix.html in your browser
echo  for a colour-coded summary of pydeax vs every reference solver.
echo ====================================================================
goto end

:failed
echo.
echo ====================================================================
echo  VERIFICATION FAILED -- see output above
echo ====================================================================
exit /b 1

:end
endlocal
