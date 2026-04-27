@echo off
python run.py --model gcn --dataset Cora --runs 5 --edge-perturbation degree-shuffle  
python run.py --model gcn --dataset CiteSeer --runs 5 --edge-perturbation degree-shuffle  
python scripts\aggregate_results.py