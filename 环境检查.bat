@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
call tools\windows.bat check
set "rc=%errorlevel%"
popd
exit /b %rc%
