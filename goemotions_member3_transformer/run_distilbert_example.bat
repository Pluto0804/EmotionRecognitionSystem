@echo off
cd /d %~dp0
python train_transformer.py --data_dir "D:\MachineLearning\期末项目\goemotions" --model_name distilbert-base-uncased --epochs 3 --batch_size 16 --max_length 128
pause
