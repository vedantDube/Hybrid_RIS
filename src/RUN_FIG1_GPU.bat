@echo off
REM Launcher for Fig 1 DRL retraining on the local GPU machine.
REM Uses Python 3.12 (where torch + transformers are installed).
REM Trains multi / llm / mlp for 3000 episodes each at the 40 dBm operating
REM point, saves experiment_data\{hybrid,llm,mlp}_rewards_3000.npy.
cd /d "C:\Users\Vedan\OneDrive\Desktop\sravarmi mam\Hybrid_RIS\Hybrid RIS\src"
echo ============================================ > fig1_gpu_train.log
echo Fig1 GPU training started %date% %time%      >> fig1_gpu_train.log
echo ============================================ >> fig1_gpu_train.log
py -3.12 run_fig1_training.py >> fig1_gpu_train.log 2>&1
echo. >> fig1_gpu_train.log
echo === LAUNCHER DONE (python exit %errorlevel%) === >> fig1_gpu_train.log
echo Training finished. Exit code %errorlevel%. See fig1_gpu_train.log
pause
