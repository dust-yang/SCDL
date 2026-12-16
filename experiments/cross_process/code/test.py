"""Evaluate the final TANO annotation."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from final_evaluation import evaluate

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    run = p.parse_args().run_dir.resolve()
    cfg = json.loads((run/'config.json').read_text())
    os.environ['TANO_BD_DATA'] = cfg['data_dir']
    os.environ['TANO_DEVICE'] = cfg.get('device', 'cpu')
    evaluate(run)
