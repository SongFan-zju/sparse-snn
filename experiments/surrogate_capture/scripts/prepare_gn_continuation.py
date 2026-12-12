"""Create a separate GN continuation directory from a trusted terminal checkpoint."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.conversion.group_neuron import GROUP_METHODS
from src.runtime import digest, save


def prepare(checkpoint, out, extra_epochs=40):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = state['config']
    base = cfg['epochs']
    if (cfg['method'] not in GROUP_METHODS or state['epoch'] != base
            or cfg.get('continuation_base_epochs') or extra_epochs <= 0):
        raise ValueError('Expected a terminal GN base checkpoint and positive extension')
    end = base + extra_epochs
    tests = list(range(base + 10, end, 10)) + [end]
    cfg.update(continuation_base_epochs=base, epochs=end, official_test_epochs=tests)
    state['inputs']['continuation_parent'] = dict(sha256=digest(checkpoint), completed_epochs=base,
                                                  completed_updates=state['optimizer_updates'])
    state.pop('final_row', None)
    name = cfg['experiment']
    recipe = {k: v for k, v in cfg.items() if k != 'experiment'}
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'experiments.json', dict(defaults={}, experiments={name: recipe}), json_format=True)
    save(out / 'latest.pt', state)
    print(f'{name} --config {out}/experiments.json --output {out} --resume --amp {state["amp"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--extra-epochs', type=int, default=40)
    args = parser.parse_args()
    prepare(args.checkpoint, args.out, args.extra_epochs)
