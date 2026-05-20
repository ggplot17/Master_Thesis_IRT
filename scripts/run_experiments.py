# Usage examples for running experiments with different datasets(by different sampling techniques):
#   python scripts/run_experiments.py                                        # BasicDataset(100000 examinees, 200 items), 1 run, no coreset
#   python scripts/run_experiments.py --dataset realistic                    # Dataset using normal sampling
#   python scripts/run_experiments.py --dataset basic --n 1000 --m 50        # Dataset using uniform sampling
#   python scripts/run_experiments.py --dataset realistic3pl --num-runs 3    # Using realistic dataset but with guessing params
import sys
import argparse
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "IRT"))

import os
os.environ['NUMEXPR_MAX_THREADS'] = '8'

from IRT.datasets import BasicDataset, RealisticDataset, Realistic3PLDataset
from IRT.utils import run_experiments

parser = argparse.ArgumentParser(description="Run IRT coreset experiments.")
parser.add_argument(
    "--dataset", choices=["basic", "realistic", "realistic3pl"], default="basic",
    help="Dataset to use (default: basic)"
)
parser.add_argument("--n", type=int, default=100000, help="Number of examinees for BasicDataset (default: 100000)")
parser.add_argument("--m", type=int, default=200,   help="Number of items for BasicDataset (default: 200)")
parser.add_argument("--num-runs", type=int, default=1, help="Number of repetitions (default: 1)")
parser.add_argument(
    "--sizes", type=int, nargs=2, default=[0, 0], metavar=("ITEMS", "EXAMINEES"),
    help="Coreset sizes for (items, examinees). 0 = no coreset (default: 0 0)"
)
args = parser.parse_args()

if args.dataset == "basic":
    dataset = BasicDataset(args.n, args.m, use_caching=False)
elif args.dataset == "realistic":
    dataset = RealisticDataset(use_caching=False)
elif args.dataset == "realistic3pl":
    dataset = Realistic3PLDataset(use_caching=False)
else:
    raise ValueError(f"Unknown dataset: {args.dataset}")
run_experiments(
    dataset=dataset,
    num_runs=args.num_runs,
    sizes=tuple(args.sizes),
    add=True,
)
