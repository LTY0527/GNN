@echo off
python run.py --model gcn --dataset Cora --runs 5 --save-curve --edge-perturbation none
python run.py --model gcn --dataset Cora --runs 5 --save-curve --edge-perturbation degree-shuffle --edge-swap-ratio 1.0
python run.py --model gcn --dataset CiteSeer --runs 5 --save-curve --edge-perturbation none
python run.py --model gcn --dataset CiteSeer --runs 5 --save-curve --edge-perturbation degree-shuffle --edge-swap-ratio 1.0
python scripts\aggregate_results.py
