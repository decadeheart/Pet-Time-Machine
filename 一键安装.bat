@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
call tools\windows.bat install
set "rc=%errorlevel%"
popd
exit /b %rc%
