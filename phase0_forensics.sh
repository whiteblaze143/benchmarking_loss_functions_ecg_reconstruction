#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/audit_v2
mkdir -p experiments/af_density_rigorous_audit_v2/{af_audit,tests}

echo "=== 1. GIT & REPOSITORY STATE ===" | tee outputs/audit_v2/00_env_inventory.txt
git status -sb | tee -a outputs/audit_v2/00_env_inventory.txt
git log -n 10 --oneline | tee -a outputs/audit_v2/00_env_inventory.txt
git branch -a | tee -a outputs/audit_v2/00_env_inventory.txt

echo -e "\n=== 2. EXISTING CODE, NOTEBOOKS & RESULT ARTIFACTS ===" | tee -a outputs/audit_v2/00_env_inventory.txt
find . -maxdepth 5 \( -name "*.py" -o -name "*.ipynb" -o -name "*.R" -o -name "*.csv" -o -name "*.parquet" -o -name "*.json" -o -name "*.md" \) \
  -not -path "*/.git/*" -not -path "*/.venv/*" -not -path "*/venv/*" -not -path "*/__pycache__/*" \
  | sort | tee -a outputs/audit_v2/00_env_inventory.txt

echo -e "\n=== 3. TARGETED GREP FOR EXISTING IMPLEMENTATION DETAILS ===" | tee outputs/audit_v2/00_code_grep.txt
grep -rnE "density|charitos|retrospective|mean|strata|cluster|brier|roc_auc|ipcw|censor|618|452|0\.946|1\.082|0\.714|AFL|AT|qrs|atr|AdditionalData|record_seconds|non_termination|termination_count" \
  --include="*.py" --include="*.R" --include="*.ipynb" --include="*.md" . 2>/dev/null \
  | head -n 400 | tee -a outputs/audit_v2/00_code_grep.txt || true

echo -e "\n=== 4. PYTHON ENVIRONMENT & INSTALLED PACKAGES ===" | tee -a outputs/audit_v2/00_env_inventory.txt
python3 -c "
import sys
print('Python:', sys.version)
for pkg in ['numpy', 'scipy', 'pandas', 'statsmodels', 'lifelines', 'sklearn', 'wfdb', 'h5py', 'pyarrow', 'pytest']:
    try:
        m = __import__(pkg)
        print(f'  {pkg}: {getattr(m, \"__version__\", \"installed\")}')
    except ImportError:
        print(f'  {pkg}: MISSING')
" | tee -a outputs/audit_v2/00_env_inventory.txt

echo -e "\n=== 5. LOCATE REAL DATASET DIRECTORIES ON VM ===" | tee -a outputs/audit_v2/00_env_inventory.txt
for p in data datasets /data /mnt/data "$HOME/data" ..; do
  if [ -d "$p" ]; then
    find "$p" -maxdepth 3 \( -iname "*iridia*" -o -iname "*shdb*" -o -iname "*ltafdb*" -o -iname "*ltaf*" \) 2>/dev/null \
      | sort -u | tee -a outputs/audit_v2/00_env_inventory.txt || true
  fi
done
