# DCD-GNN

## Requirements

python == 3.10.15

torch == 1.12.1

cuda == 11.6

## Results:
Please note that hyperparameters need to be adjusted manually. Different versions of PyTorch may affect model performance. 
Therefore, fine-tuning of parameters (including but not limited to hyperparameters and random seeds) may be necessary to
reproduce the results reported in this paper.

## Dual-channel Dynamic Graph Neural Networks with Adaptive Adjacency Learning and Multi-scale Representation Fusion
We run 'dcd_training' to get the results of DCD-GNN. For example, python dcd_training.py --dataset cora 
--optimizer RMSprop --pro_dropout 0.45 --lin_dropout 0.2 --weight_decay 0.005 --layers1 2 --eta -0.5 --eta0 -0.5

## Citation
If using this code, please cite this paper.

