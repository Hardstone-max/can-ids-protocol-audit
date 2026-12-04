@echo off
set OCD=E:\SCI\deployment\openocd\xpack-openocd-0.12.0-7\bin\openocd.exe
set P=%~dp0..\out\b1\build_minmax70\firmware_can_minmax70.elf
set ELF=%P:\=/%
"%OCD%" -f interface/stlink.cfg -c "transport select swd" -c "adapter speed 100" -f target/stm32f4x.cfg -c "program %ELF% verify; reset run; shutdown"
echo EXITCODE=%ERRORLEVEL%
