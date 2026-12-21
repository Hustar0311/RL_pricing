#!/bin/bash
# Round 20: platform environment record (read-only).  Run inside a job (nvidia-smi needs the GPU node) or on the login node (then nvidia-smi is absent and says so).
# Output: $RLP_ROOT/env_record/{conda_env_export.yml,pip_freeze.txt,nvidia_smi.txt,module_list.txt,system.txt,torch.txt}
export RLP_ROOT="${RLP_ROOT:-$HOME/rlp}"
source "$RLP_ROOT/miniconda3/bin/activate" rlp
O="$RLP_ROOT/env_record"; mkdir -p "$O"
conda env export > "$O/conda_env_export.yml" 2>&1
pip freeze > "$O/pip_freeze.txt" 2>&1
( nvidia-smi; nvidia-smi -q | head -60 ) > "$O/nvidia_smi.txt" 2>&1
( source /etc/profile 2>/dev/null; module list ) > "$O/module_list.txt" 2>&1
( hostname; date; uname -a; cat /etc/os-release; lscpu | head -20; free -g; df -h "$RLP_ROOT" ) > "$O/system.txt" 2>&1
python -c "import torch,sys;print(sys.version);print('torch',torch.__version__,'cuda build',torch.version.cuda,'cuda available',torch.cuda.is_available(),'cudnn',torch.backends.cudnn.version())" > "$O/torch.txt" 2>&1
ls -la "$O"
