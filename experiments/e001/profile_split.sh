#!/usr/bin/env bash
# Profile one pixel parquet column by column with labcoat/lcprofile.py, then join into one profile CSV.
# usage: profile_split.sh <python> <parquet> <split>
set -euo pipefail
PY=$1; F=$2; S=$3; D=experiments/e001/_prof/$S; mkdir -p $D
$PY -c "import pyarrow.parquet as pq,sys;print('\n'.join(c for c in pq.ParquetFile(sys.argv[1]).schema.names if c not in {'id','point','fid','SHAPE_LEN','crop_id','crop_name'}))" $F \
 | xargs -P 8 -I{} $PY labcoat/lcprofile.py $F --columns {} --out $D/{}.csv
$PY - $D experiments/e001/profile_$S.csv <<'PYEOF'
import csv,glob,sys
rows=[];hdr=None
for p in sorted(glob.glob(sys.argv[1]+'/*.csv')):
    with open(p) as f:
        r=list(csv.reader(f)); hdr=r[0]; rows+=r[1:]
with open(sys.argv[2],'w',newline='') as f:
    w=csv.writer(f); w.writerow(hdr); w.writerows(rows)
print(sys.argv[2],len(rows),'columns')
PYEOF
