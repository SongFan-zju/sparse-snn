"""Read/reconstruct one captured layer/step; no GPU or training data needed."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.jacobian_capture import load_layer_step


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('shard',type=Path)
    p.add_argument('--layer',default='relu')
    p.add_argument('--step',type=int,required=True)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    record=load_layer_step(args.shard,args.layer,args.step)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.output,**record)
    result={k:list(v.shape) for k,v in record.items() if isinstance(v,np.ndarray)}
    if 'J_temporal' in record:
        J=record['J_diagonal']+record['J_temporal']
        result.update(maximum_VJP_error=float(np.max(np.abs(
            np.einsum('nts,nt->ns',J,record['output_adjoint'])-record['input_adjoint']))),
            negative_temporal_entries=int((record['J_temporal']<0).sum()))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
