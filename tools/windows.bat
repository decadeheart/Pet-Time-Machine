@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "action=%~1"
set "distro=Ubuntu-24.04"
if /i "%PTM_DISTRO%"=="Ubuntu" set "distro=Ubuntu"
where.exe wsl.exe >nul 2>nul || goto needwsl
wsl.exe -d %distro% --cd "%CD%" --exec test -r tools/local.py
if not "%errorlevel%"=="0" goto needwsl
wsl.exe -d %distro% --cd "%CD%" --exec bash tools/local.sh "%action%"
set "rc=%errorlevel%"
if not "%rc%"=="0" echo 请查看上方错误信息和 docs\安装与排错.md。
goto finish

:needwsl
echo 请在本机磁盘完整解压项目，并确认已安装 WSL 2 和 Ubuntu-24.04。
echo 首次安装请用管理员 PowerShell 运行以下命令，按提示重启并设置 Ubuntu 用户。
echo   wsl --install -d Ubuntu-24.04
echo 已安装请检查发行版名称和版本。
echo   wsl --list --verbose
echo 如 Ubuntu 24.04 登记为 Ubuntu，请参阅 docs\安装与排错.md。
set "rc=1"

:finish
if not defined PTM_NO_PAUSE pause
exit /b %rc%
