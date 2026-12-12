"""Train a paper recipe with explicit data, weights, and output paths."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import parser, setup
from src.training import train


def main():
    p = parser(__doc__)
    p.add_argument('--data', required=True, help='Extracted CIFAR directory or its parent')
    p.add_argument('--source', help='ReLU ANN for QAT; QCFS ANN for SNN adaptation')
    p.add_argument('--teacher', help='Frozen ReLU ANN for KD recipes')
    p.add_argument('--teacher-target-cache', type=Path, help='Share exact CIFAR-100 KD targets across matched runs')
    p.add_argument('--thresholds', help='Optional saved channel thresholds for QAT initialization')
    p.add_argument('--output', required=True, help='New experiment directory')
    p.add_argument('--batch-size', type=int, help='Override the paper batch size for available memory')
    p.add_argument('--data-parallel', action='store_true', help='Use all visible GPUs with local BN')
    p.add_argument('--resume', action='store_true', help='Resume output/latest.pt')
    p.add_argument('--checkpoint-every', type=int, default=5)
    p.add_argument('--amp', choices=('none', 'float16', 'bfloat16'), default='none')
    p.add_argument('--capture-every', type=int, default=0, help='Sample step 1 and every N updates; 0 disables')
    p.add_argument('--capture-examples', type=int, default=4)
    p.add_argument('--capture-features', type=int, default=128)
    p.add_argument('--probe-every', type=int, default=40, help='Fixed probe every N epochs and at the endpoints; 0 disables')
    p.add_argument('--probe-examples', type=int, default=4)
    p.add_argument('--milestone-every', type=int, default=40, help='Keep a recoverable checkpoint every N epochs during capture')
    p.add_argument('--stop-after-epoch', type=int, help='Save and exit at this epoch; --resume retains the original schedule')
    args = p.parse_args()
    if args.checkpoint_every < 1:
        p.error('--checkpoint-every must be positive')
    cfg, device = setup(args)
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= cfg['epochs']:
        p.error('--stop-after-epoch must be within the original schedule')
    if args.batch_size is not None:
        cfg['batch_size'] = args.batch_size
    train(cfg, args, device)


if __name__ == '__main__':
    main()
