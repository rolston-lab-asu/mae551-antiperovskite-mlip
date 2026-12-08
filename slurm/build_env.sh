set -euo pipefail
export PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1
/scratch/USER/venvs/mae551-cu124/bin/python -m pip install -q mace-torch==0.3.17 ase==3.29.0 e3nn==0.4.4 numpy==2.4.6 scipy==1.17.1 matscipy==1.3.1 torch-ema==0.3 torchmetrics==1.9.0 opt_einsum==3.4.0 h5py==3.16.0 lmdb==3.0.0 orjson==3.13.0 prettytable==3.18.0 ConfigArgParse==1.9.0 matplotlib==3.11.2
/scratch/USER/venvs/mae551-cu124/bin/python -c "import torch,mace,ase;print(\"OK\",torch.__version__,torch.version.cuda,mace.__version__,ase.__version__)"
