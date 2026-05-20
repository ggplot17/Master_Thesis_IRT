import pandas as pd
from pathlib import Path
_DATA_DIR = Path(__file__).resolve().parent.parent / ".data-cache"
X_10000 = pd.read_csv(_DATA_DIR / "Labels.csv", delimiter=";", header=0, index_col=0).T.to_numpy() * 2 - 1
X_200= X_10000[:,:200]


print (X_200.shape)