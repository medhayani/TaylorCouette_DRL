@echo off
REM Lance un script Python du depot dans WSL, avec un environnement conda.
REM A adapter : chemin de conda (~/miniforge3) et nom de l'environnement (ENV).
REM Usage :  scripts\lancer_wsl.bat                         -> src/validate.py
REM          scripts\lancer_wsl.bat src/baseline.py
REM          scripts\lancer_wsl.bat src/train.py --mode marl --episodes 500 --workers 2 --name TC_MARL
REM          scripts\lancer_wsl.bat src/evaluate.py --name TC_MARL
set "ENV=drlrbc2d"
set "ARGS=%*"
if "%ARGS%"=="" set "ARGS=src/validate.py"
pushd "%~dp0.."
wsl --cd "%CD%" -- bash -lc "source ~/miniforge3/bin/activate %ENV% && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2 && python -u %ARGS%"
popd
