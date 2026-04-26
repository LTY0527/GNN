@echo off
python run.py --model mlp --dataset CiteSeer --runs 5 --save-curve
python run.py --model gcn --dataset CiteSeer --runs 5 --save-curve
python run.py --model gat --dataset CiteSeer --runs 5 --save-curve
python run.py --model graphsage --dataset CiteSeer --runs 5 --save-curve
python scripts\aggregate_results.py
