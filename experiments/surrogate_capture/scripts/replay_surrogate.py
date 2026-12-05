"""Replay recorded signed-ECL node VJPs or export Figure 3 paired observations."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from src.conversion.paper_surrogates import PAPER_SURROGATES
from src.runtime import save
from src.surrogate_replay import compare_trace, figure3, read_trace, scheduled_state, state_from_file


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('trace', type=Path, help='HDF5 shard or legacy J NPZ')
    p.add_argument('--layer')
    p.add_argument('--step', type=int)
    p.add_argument('--limit', type=int)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--state', action='append', default=[], metavar='METHOD=PATH[#STEP]')
    p.add_argument('--scheduled-controls', action='store_true',
                   help='Fill missing states using explicit counterfactual schedules')
    p.add_argument('--schedule-epochs', type=int, help='Horizon for counterfactual schedules; defaults to trace recipe')
    p.add_argument('--matrix', action='store_true', help='Export every basis VJP as B[trajectory,output_time,input_time]')
    p.add_argument('--figure3', action='store_true')
    p.add_argument('--alpha', type=float, default=1/8)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.limit is not None and a.limit < 1:
        p.error('--limit must be positive')
    record = read_trace(a.trace, a.layer, a.step)
    states = {}
    for payload in a.state:
        method, _, value = payload.partition('=')
        if method not in PAPER_SURROGATES or not value:
            p.error('--state expects adali=PATH or dspike=PATH')
        path, sep, step = value.partition('#')
        state, provenance = state_from_file(path, str(record['layer']), int(step) if sep else None)
        if state['method'] != method:
            p.error(f'{path} stores {state["method"]}, not {method}')
        states[method] = state, provenance
    if a.scheduled_controls:
        metadata = json.loads(record.get('metadata','{}'))
        epochs = a.schedule_epochs or metadata.get('recipe',{}).get('epochs')
        if not epochs:
            p.error('Historical traces need --schedule-epochs for counterfactual schedules')
        for method in PAPER_SURROGATES:
            if method != record.get('method') and method not in states:
                states[method] = scheduled_state(method,int(record['epoch']),epochs)
    arrays, summary = compare_trace(record, states, matrix=a.matrix, limit=a.limit)
    if a.figure3:
        arrays = figure3(record, arrays, a.alpha)
        summary['figure3'] = dict(alpha=a.alpha, j_index_base=0, samples=len(arrays['observed']),
            delay='first return to equal cumulative signed count after divergence, -1 if undefined',
            selection='all sampled tracks and adjacent pairs, including zero predictions')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    temp = a.output.with_suffix('.partial')
    with temp.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temp.replace(a.output)
    save(a.output.with_suffix('.json'), summary, json_format=True)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
