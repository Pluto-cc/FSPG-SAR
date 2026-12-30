#!/usr/bin/env bash
# Regenerate RSDD-SAR priors and training-only statistics after augmentation.
# Usage: bash prepare_rsdd_aug700.sh /path/to/RSDD-SAR_aug700
set -euo pipefail

FSPG_PREP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RSDD_PREP_ROOT="${1:-$FSPG_PREP_DIR/datasets/RSDD-SAR_aug700}"
FSPG_PREP_PYTHON="${FSPG_PREP_PYTHON:-python}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
cd "$FSPG_PREP_DIR"

"$FSPG_PREP_PYTHON" - "$RSDD_PREP_ROOT" <<'PY'
from pathlib import Path
import json
import sys

root = Path(sys.argv[1]).resolve()
extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
seen = set()
for split, expected in (('train', 500), ('val', 100), ('test', 100)):
    directory = root / 'realSAR' / split
    paths = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions]
    stems = {p.stem for p in paths}
    if len(paths) != expected or len(stems) != expected:
        raise ValueError(f'{directory}: expected {expected} uniquely named images, found {len(paths)}')
    if seen & stems:
        raise ValueError(f'Overlapping image stems across splits: {sorted(seen & stems)[:5]}')
    seen |= stems
    missing = [stem for stem in sorted(stems) if not (root / 'Annotations' / (stem + '.xml')).is_file()]
    if missing:
        raise FileNotFoundError(f'{split}: missing XML: {missing[:5]}')
    print(f'{split}: {expected} RealSAR/XML pairs')
manifest = root / 'augmentation_manifest.jsonl'
if manifest.is_file():
    lineage = {}
    for line in manifest.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        lineage.setdefault(row['source_id'], set()).add(row['split'])
    if any(len(splits) != 1 for splits in lineage.values()):
        raise ValueError('Augmentation manifest contains cross-split source groups')
PY

# Generate all modalities while mirroring the already-fixed split directories.
# These commands use fixed q=50 for both regions and the default physical profile.
"$FSPG_PREP_PYTHON" -X faulthandler prior.py \
  --img_dir "$RSDD_PREP_ROOT/realSAR" \
  --xml_dir "$RSDD_PREP_ROOT/Annotations" \
  --output_dir "$RSDD_PREP_ROOT" \
  --preserve_split_layout \
  --prior_model physics_spectral \
  --frequency_source real \
  --frequency_normalization none \
  --roughness_assignment fixed \
  --land_roughness_q 50 \
  --sea_roughness_q 50 \
  --fft_window 64 \
  --fft_stride 16 \
  --seed 2026 \
  --overwrite

# The analytic input and the RealSAR descriptor target use separate transforms.
for RSDD_PREP_PRODUCT in frequency_prior frequency_input; do
  if [[ "$RSDD_PREP_PRODUCT" == frequency_prior ]]; then
    RSDD_PREP_STATS="$RSDD_PREP_ROOT/frequency_stats_train.json"
  else
    RSDD_PREP_STATS="$RSDD_PREP_ROOT/frequency_input_stats_train.json"
  fi

  "$FSPG_PREP_PYTHON" -X faulthandler prior.py \
    --fit_frequency_stats "$RSDD_PREP_ROOT/$RSDD_PREP_PRODUCT/train" \
    --stats_output "$RSDD_PREP_STATS"

  "$FSPG_PREP_PYTHON" -X faulthandler prior.py \
    --apply_frequency_stats "$RSDD_PREP_STATS" \
    --frequency_prior_dirs \
      "$RSDD_PREP_ROOT/$RSDD_PREP_PRODUCT/train" \
      "$RSDD_PREP_ROOT/$RSDD_PREP_PRODUCT/val" \
      "$RSDD_PREP_ROOT/$RSDD_PREP_PRODUCT/test"
done

"$FSPG_PREP_PYTHON" check_frequency_data.py \
  --dataset_root "$RSDD_PREP_ROOT" \
  --prior_name scattering

# The existing checker above covers targets; also validate every analytic input.
"$FSPG_PREP_PYTHON" - "$RSDD_PREP_ROOT" <<'PY'
from pathlib import Path
import json
import sys
import numpy as np
from check_frequency_data import load_stats, validate_npz

root = Path(sys.argv[1]).resolve()
mean, std = load_stats(root / 'frequency_input_stats_train.json')
for filename in ('frequency_stats_train.json', 'frequency_input_stats_train.json'):
    payload = json.loads((root / filename).read_text(encoding='utf-8'))
    if payload.get('sample_files') != 500:
        raise ValueError(f'{filename}: expected statistics fitted from 500 training files')
for split, expected in (('train', 500), ('val', 100), ('test', 100)):
    files = sorted((root / 'frequency_input' / split).glob('*.npz'))
    real_stems = {p.stem for p in (root / 'realSAR' / split).iterdir()
                  if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}}
    if len(files) != expected or {p.stem for p in files} != real_stems:
        raise ValueError(f'{split}: analytic frequency-input pairing/count mismatch')
    for path in files:
        validate_npz(path, mean, std, numerical=True, atol=2e-5, rtol=2e-5)
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata_json'].item()))
        if metadata.get('source') != 'physics_parameter_spectral_prior':
            raise ValueError(f'{path}: expected an analytic frequency input')
    print(f'Analytic frequency input PASSED: {split}={expected}')
PY

# Use the same XML-based regional ROI protocol for fitting and later evaluation.
# Evaluation-only statistics are optional; they are not needed by train.py.
if [[ "${FSPG_PREP_GLCM:-0}" == "1" ]]; then
"$FSPG_PREP_PYTHON" stdzhibiao.py \
  --real_dir "$RSDD_PREP_ROOT/realSAR/train" \
  --xml_dir "$RSDD_PREP_ROOT/Annotations" \
  --fit_glcm_stats "$RSDD_PREP_ROOT/glcm_stats_train.json" \
  --regions land sea \
  --eval_size 256 \
  --patch_size 32 \
  --patch_stride 16 \
  --glcm_levels 32 \
  --glcm_distances 1 2 4 \
  --glcm_angles 0 45 90 135 \
  --obb_order native \
  --angle_unit radians
fi

printf 'RSDD-SAR preprocessing complete: %s\n' "$RSDD_PREP_ROOT"
printf 'Fixed splits: train=500, val=100, test=100. No split script was run.\n'
