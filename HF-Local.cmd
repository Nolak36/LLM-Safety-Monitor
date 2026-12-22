@echo off
if "%~1"=="" (
 echo Drag a local Transformers model folder onto this file, or pass its path.
 pause
 exit /b 1
)
setlocal
set "LANGUAGE=zh"
if /i "%~2"=="en" set "LANGUAGE=en"
call "%~dp0Launch.cmd" --model "%~f1" --lang %LANGUAGE%
