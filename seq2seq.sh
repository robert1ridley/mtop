model_name="mt5-small" # Experiments carried out on mt5 series (mt5-base, mt5-large, mt5-xxl)
python seq2seq.py --epochs 2 --results_dir ./results/mtop/${model_name}-fine-tune/ --model_name ${model_name} --debug # Remove --debug for full training and train on 50 epochs
