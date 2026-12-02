# ---- Tables 3-6: In-sample (3,4) and Bolivia (5,6),  ----
# python exp/train.py --version Table_3_4_5_6 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func bce --wce_zero 0.7 --wce_one 0.3
# python exp/train.py --version Table_3_4_5_6 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func diceloss
# python exp/train.py --version Table_3_4_5_6 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func focal
python exp/train.py --version Table_3_4_5_6 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func lovasz
# python exp/train.py --version Table_3_4_5_6 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func tversky --tv_alpha 0.3 --tv_beta 0.7 --tv_gamma 1.33

# after this.. infer each model on Timor (Tables 7, 8)

# ---- Tables 10-13: Tversky ablation, seeds 12 21 48 80 124 ----
# python exp/train.py --version Table_11_12_13 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func tversky --tv_alpha 0.3 --tv_beta 0.7 --tv_gamma 1.0
# python exp/train.py --version Table_11_12_13 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func tversky --tv_alpha 0.3 --tv_beta 0.7 --tv_gamma 0.75
# python exp/train.py --version Table_11_12_13 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func tversky --tv_alpha 0.3 --tv_beta 0.7 --tv_gamma 2.0
# python exp/train.py --version Table_11_12_13 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func tversky --tv_alpha 0.5 --tv_beta 0.5 --tv_gamma 1.0
# python exp/train.py --version Table_11_12_13 --epochs 100 --batch_size 12 --learning_rate 5e-4 --seeds 12 21 48 80 124 --loss_func tversky --tv_alpha 0.7 --tv_beta 0.3 --tv_gamma 1.0

# Table 13 (Timor) reuses checkpoints from this ablation:
#   Prithvi U-Net (0.3, 0.7, 0.75) seed 48, U-Net (0.3, 0.7, 2.0) seed 12, and the standalone Prithvi pick.