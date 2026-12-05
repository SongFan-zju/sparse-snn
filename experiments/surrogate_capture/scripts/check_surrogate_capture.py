"""Validate capture, reading and actual task VJPs on short synthetic and CIFAR batches."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from src.config import recipe
from src.conversion.paper_surrogates import PAPER_SURROGATES, set_adali_epoch, surrogate_state
from src.data import load_cifar
from src.models.factory import convert, load_ann, load_qat
from src.runtime import configure, cpu_state, digest, generators, save
from src.surrogate_capture import SurrogateCapture
from src.surrogate_replay import (METHODS, compare_trace, figure3, hard_trace, local_vjp, read_trace,
    scheduled_state)
from src.training import optimizer_for, train, train_epoch


CONFIG = Path(__file__).resolve().parents[1]/'configs/surrogate_capture_cifar100.json'


def synthetic():
    x = torch.tensor([[.55, .5, .1, 0.],[.1, .01, .05, 0.],[.1, -.013, -.1, 0.],
                      [.1, -.001, -.05, 0.]])
    theta = torch.ones(x.shape[1])
    initial = .5*theta, torch.zeros_like(theta)
    y = hard_trace(x, theta, initial)
    assert y['spike'][0].tolist() == [1.,0.,0.,0.]
    assert y['spike'][1,1] == 1 and y['spike'][2,1] == -1
    assert torch.count_nonzero(y['spike'][:,2:]) == 0
    g = torch.tensor([[.5,-.2,.7,.3],[-.25,.7,1.0,-.2],[.1,-.8,.2,1.0],[1.2,-.3,.0,.4]])
    delta = torch.zeros_like(x)
    delta[0], delta[1] = .125, -.125
    plus, minus = (hard_trace(x + sign*delta,theta,initial) for sign in (1,-1))
    assert plus['count_after'][0,0] != minus['count_after'][0,0]
    assert plus['count_after'][1,0] == minus['count_after'][1,0]
    assert sum(g[:,0]*(plus['output']-minus['output'])[:,0]) != 0
    result = {}
    for method in METHODS:
        parameters = scheduled_state(method,20,160)[0] if method in PAPER_SURROGATES else None
        actual, h, B = local_vjp(method,x,theta,initial,g,parameters=parameters,matrix=True)
        assert torch.equal(actual, y['output'])
        assert not torch.all(h == 0)
        verification = torch.einsum('ntj,tn->jn', B, g)
        torch.testing.assert_close(h, verification, atol=2e-6, rtol=2e-5)
        assert torch.count_nonzero(torch.triu(B,diagonal=1)) == 0
        result[method] = float((verification-h).abs().max())
    return result


def one_batch(args, cfg, raw, labels, *, recording):
    device = configure(args.device,cfg['seed'],threads=2)
    if device.type == 'cuda':
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(args.memory_cap_gib * 2**30 / total, device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    autocast = (lambda:torch.autocast(device.type,dtype=getattr(torch,args.amp))) if args.amp!='none' else nullcontext
    scaler = torch.amp.GradScaler('cuda', init_scale=256.) if args.amp=='float16' else None
    model = convert(load_qat(args.source,cfg),cfg,training=True).to(device)
    teacher = load_ann(args.teacher,cfg).to(device).eval().requires_grad_(False) if args.teacher else None
    cfg = dict(cfg,kd_weight=cfg['kd_weight'] if teacher is not None else 0.)
    streams = generators(cfg['seed'])
    optimizer = optimizer_for(model,cfg)
    set_adali_epoch(model, 2, cfg['epochs'])
    recorder = None
    if recording:
        settings = dict(every=1,examples=min(4,cfg['batch_size']),features=128,probe_every=40,probe_examples=4,
                        milestone_every=40)
        recorder = SurrogateCapture(model, args.output/f"{cfg['method']}_t{cfg['timesteps']}",
            cfg=cfg,inputs={'source_sha256':digest(args.source)},code_version={'scope':'local verification'},
            settings=settings)
        recorder.start_epoch(2)
    logits, raw_grads = [], {}
    handles = [model.register_forward_hook(lambda _m, _x, y: logits.append(y.detach().cpu().clone()))]
    def preserve(name):
        def store(gradient):
            raw_grads[name] = gradient.detach().cpu().clone()
        return store
    for name, param in model.named_parameters():
        handles.append(param.register_hook(preserve(name)))
    # Actual CIFAR image IDs, crop/flip and mix policy from the production runner.
    indices = np.arange(100, 100+cfg['batch_size'])
    started = time.perf_counter()
    row = train_epoch(model,model,optimizer,teacher,raw,labels,indices,streams,cfg,device,
                      capture=recorder,autocast=autocast,scaler=scaler)
    for handle in handles:
        handle.remove()
    shard = recorder.finish_epoch() if recorder else None
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    measured = dict(seconds=time.perf_counter()-started, loss=row['loss'],
        peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
        peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None)
    if recorder:
        before = cpu_state(model)
        with torch.no_grad():
            grads = {p:p.grad.clone() for p in model.parameters() if p.grad is not None}
        probe = recorder.run_probe(raw,labels,device,2,1,streams,autocast,optimizer_updates=1)
        assert all(torch.equal(v.detach().cpu(), before[k]) for k,v in model.state_dict().items())
        assert all(torch.equal(p.grad,v) for p,v in grads.items())
        recorder.close()
        measured.update(shard=shard,probe=probe)
    return measured, (logits, raw_grads, cpu_state(model), surrogate_state(model))


def same(left,right):
    assert left[3] == right[3]
    assert all(torch.equal(a,b) for a,b in zip(left[0],right[0]))
    for ref, candidate in zip(left[1:3],right[1:3]):
        assert ref.keys() == candidate.keys()
        for name,value in ref.items():
            torch.testing.assert_close(candidate[name],value,rtol=0.,atol=0.,equal_nan=True)


def resume_check(args, raw, labels):
    device = torch.device(args.device)
    results = {}
    for method in PAPER_SURROGATES:
        cfg = recipe(f'r18-{method}-l2t2',CONFIG)
        cfg.update(epochs=2,batch_size=2,teacher_chunk=2,kd_weight=0.,
                   training_examples=2,use_full_cifar100_training_set=False,
                   official_test_epochs=[],warmup_epochs=1)
        folders = {kind:args.output/f'resume_{method}_{kind}' for kind in ('continuous','split')}
        for kind,out in folders.items():
            run = SimpleNamespace(output=out, source=args.source, teacher=None, thresholds=None,
                data=args.data, split_file=CONFIG, resume=False, data_parallel=False, amp=args.amp,
                capture_every=1,capture_examples=1,capture_features=4,probe_every=1,
                probe_examples=1,milestone_every=1,checkpoint_every=1,
                stop_after_epoch=1 if kind=='split' else None)
            with patch('src.training.load_cifar', return_value=(raw,labels)), patch(
                    'src.training.partitions', return_value={'training':np.array([10,19])}):
                configure(args.device,cfg['seed'],threads=2)
                train(cfg,run,device)
                if kind=='split':
                    # Simulate a future shard surviving an interruption before the checkpoint.
                    root = out/'jacobians'
                    (root/'epoch_0002.h5.partial').write_text('interrupted')
                    run.resume = True
                    run.stop_after_epoch = None
                    configure(args.device,cfg['seed'],threads=2)
                    train(cfg,run,device)
                    assert len(list(root.glob('interrupted/*/epoch_0002.h5.partial')))==1
        saved = [torch.load(out/'latest.pt',map_location='cpu',weights_only=False) for out in folders.values()]
        for key in ('surrogate_state','scaler','scheduler','optimizer_updates','steps'):
            assert saved[0][key] == saved[1][key], key
        assert all(torch.equal(a,saved[1]['model'][n]) for n,a in saved[0]['model'].items())
        for key in ('order','augment','torch'):
            assert torch.equal(saved[0]['rng'][key],saved[1]['rng'][key])
        state = []
        for out in folders.values():
            record = read_trace(out/'jacobians/epoch_0002.h5','relu',2)
            state.append(record['native_state'])
            assert record['global_step']==2
        assert state[0] == state[1]
        results[method] = dict(next_step_state_identical=True, model_bitwise_identical=True,
            optimizer_updates=saved[0]['optimizer_updates'], profile_amp=args.amp)
    return results


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--teacher',type=Path)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--amp',choices=('none','float16','bfloat16'),default='none')
    p.add_argument('--memory-cap-gib',type=float,default=2.)
    p.add_argument('--horizons',type=int,nargs='+',default=[2,4])
    p.add_argument('--resume-check',action='store_true')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    report=dict(synthetic_max_abs_errors=synthetic(),real_batches=[],amp=args.amp,device=args.device)
    raw,labels=load_cifar(args.data,'cifar100','train')
    for T in args.horizons:
        for method in PAPER_SURROGATES:
            cfg=recipe(f'r18-{method}-l2t4',CONFIG)
            cfg.update(timesteps=T,batch_size=args.batch_size)
            baseline,before=one_batch(args,cfg,raw,labels,recording=False)
            candidate,after=one_batch(args,cfg,raw,labels,recording=True)
            same(before,after)
            audits={}
            for layer in ('relu','layer1.0.relu1','layer4.0.relu2'):
                record=read_trace(candidate['shard']['path'],layer,1)
                assert {'mix_sample_ids','labels1','labels2'} <= record.keys()
                states={key:scheduled_state(key,2,160) for key in PAPER_SURROGATES if key!=method}
                arrays,summary=compare_trace(record,states,matrix=True,limit=32)
                audit=summary['native']['B_transpose_g_vs_recorded']
                assert audit['max_abs'] is not None
                tolerance=5e-5 if args.amp=='none' else .08
                assert audit['relative_l2'] < tolerance or audit['max_abs'] < 1e-8, (method,layer,audit)
                counts=figure3(record,arrays,1/8)
                assert len(counts['observed'])==len(arrays['theta'])*(T-1)
                audits[layer]=summary['native']
            report['real_batches'].append(dict(method=method,T=T,baseline=baseline,capture=candidate,
                bitwise_logits_parameter_grads_update_and_method_state=True, audits=audits,
                block_seconds_overhead=candidate['seconds']-baseline['seconds']))
    if args.resume_check:
        report['resume']=resume_check(args,raw,labels)
    save(args.output/'validation.json',report,json_format=True)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
