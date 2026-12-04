"""Run APPNP (PyTorch) on one dataset with the paper's settings; write metrics JSON.

Usage: python run_experiment.py --dataset cora_ml [--nseeds 20] [--niter 5] [--out metrics.json]
Metrics are test accuracies in percent (paper scale).
"""
import argparse
import json
import logging
import numpy as np
import torch

from ppnp.pytorch import PPNP
from ppnp.pytorch.training import train_model
from ppnp.pytorch.earlystopping import stopping_args
from ppnp.pytorch.propagation import PPRPowerIteration
from ppnp.data.io import load_dataset

TEST_SEEDS = [
    2144199730, 794209841, 2985733717, 2282690970, 1901557222,
    2009332812, 2266730407, 635625077, 3538425002, 960893189,
    497096336, 3940842554, 3594628340, 948012117, 3305901371,
    3644534211, 2297033685, 4092258879, 2590091101, 1694925034]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='cora_ml')
    p.add_argument('--nseeds', type=int, default=20)
    p.add_argument('--niter', type=int, default=5)
    p.add_argument('--out', default='metrics.json')
    a = p.parse_args()
    logging.basicConfig(format='%(asctime)s: %(message)s', level=logging.INFO + 2)
    torch.set_num_threads(4)

    graph = load_dataset(a.dataset)
    graph.standardize(select_lcc=True)
    ms = a.dataset in ('ms_academic', 'microsoft_academic')
    alpha = 0.2 if ms else 0.1
    split = {'ntrain_per_class': 20, 'nstopping': 500, 'nknown': 5000 if ms else 1500}
    model_args = {'hiddenunits': [64], 'drop_prob': 0.5,
                  'propagation': PPRPowerIteration(graph.adj_matrix, alpha=alpha, niter=10)}
    accs = []
    k = 0
    for seed in TEST_SEEDS[:a.nseeds]:
        split['seed'] = seed
        for j in range(a.niter):
            k += 1
            _, r = train_model(a.dataset, PPNP, graph, model_args, 0.01, 5e-3,
                               split, stopping_args, True, 'cpu', 1000 * seed % 2**31 + j, 1000)
            accs.append(float(r['valtest']['accuracy']) * 100)
            logging.log(22, f"run {k}: {accs[-1]:.2f}")
    out = {'test_accuracy': float(np.mean(accs)), 'n_runs': len(accs)}
    json.dump(out, open(a.out, 'w'))
    print(out)


if __name__ == '__main__':
    main()
