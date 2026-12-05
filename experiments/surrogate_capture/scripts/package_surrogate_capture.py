"""Package completed surrogate training captures into downloadable tar parts."""
import argparse
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py

from src.runtime import digest, save


def files_for_run(run, expected_epochs):
    summary = json.loads((run/'summary.json').read_text())
    cfg = summary['config']
    if (summary['status'] != 'complete' or cfg['epochs'] != expected_epochs
            or summary['final']['epoch'] != expected_epochs):
        raise ValueError(f'{run}: expected a completed {expected_epochs}-epoch run')
    root = run/'jacobians'
    metadata = json.loads((root/'run.json').read_text())
    settings = metadata['sampling']
    states = json.loads((root/'method_states.json').read_text())
    files = [run/key for key in ('config.json','summary.json','epochs.jsonl')]
    files += [root/key for key in ('run.json','method_states.json')]
    rows = [json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
    if [row['epoch'] for row in rows] != list(range(1,expected_epochs+1)):
        raise ValueError(f'{run}: missing or duplicate committed epochs')
    probe_every = settings['probe_every']
    probe_epochs = set(range(0, expected_epochs+1,probe_every)) | {expected_epochs} if probe_every else set()
    if probe_epochs:
        files.append(root/'probe_input.npz')
    seen = set()
    index = []
    for epoch in range(expected_epochs+1):
        expected = set()
        if epoch:
            previous_step = rows[epoch-2]['steps'] if epoch > 1 else 0
            expected = {step for step in range(previous_step+1,rows[epoch-1]['steps']+1)
                        if step==1 or step % settings['every']==0}
            if len(expected) != rows[epoch-1]['capture']['steps']:
                raise ValueError(f'{run}: incorrect sample count at epoch {epoch}')
        for is_probe in (False, True):
            if is_probe and epoch not in probe_epochs:
                continue
            if not is_probe and not expected:
                continue
            location = root/'probes' if is_probe else root
            shard = location/f'epoch_{epoch:04d}.h5'
            with h5py.File(shard) as file:
                step_keys = set(file['steps'])
                expected_steps = 1 if is_probe else rows[epoch-1]['capture']['steps']
                if (file.attrs['schema'] != metadata['schema'] or file.attrs['run_id'] != metadata['run_id']
                        or file.attrs['epoch'] != epoch or file.attrs['T'] != cfg['timesteps']
                        or file.attrs['method'] != cfg['method']
                        or not file.attrs['complete'] or file.attrs['committed_steps'] != expected_steps
                        or len(step_keys) != expected_steps):
                    raise ValueError(f'{shard}: shard identity or committed step count differs')
                for key in step_keys:
                    identity = ('probe' if is_probe else 'train', key)
                    if identity in seen or file['steps'][key].attrs['method_state_id'] not in states:
                        raise ValueError(f'{shard}: duplicate step or missing method state')
                    seen.add(identity)
                if not is_probe and set(map(int,step_keys)) != expected:
                    raise ValueError(f'{shard}: sample positions differ from the requested frequency')
                index.append(dict(epoch=epoch, type='probe' if is_probe else 'train',
                    shard=shard.relative_to(run).as_posix(), steps=sorted(map(int,step_keys))))
            files.append(shard)
    expected_nodes = {1, expected_epochs} | set(cfg.get('official_test_epochs',[]))
    files.extend(path for epoch in sorted(expected_nodes)
                 if (path:=run/f'test_epoch{epoch}.json').is_file())
    milestone_epochs = set(range(0, expected_epochs+1,settings['milestone_every'])) | {expected_epochs}
    checkpoints = [run/f'epoch{epoch}.pt' for epoch in sorted(milestone_epochs)]
    if any(not path.is_file() for path in checkpoints):
        raise ValueError(f'{run}: recoverable milestone checkpoint missing')
    if not any(item['type']=='train' for item in index):
        raise ValueError(f'{run}: no complete training trajectory shards')
    return files, checkpoints, index, metadata['run_id']


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--epochs',type=int,default=160,help='Expected formal training budget')
    p.add_argument('--include-checkpoints',action='store_true')
    p.add_argument('--part-mib',type=int,default=1800)
    a = p.parse_args()
    if a.epochs < 1 or not 1 <= a.part_mib <= 1800:
        p.error('Use a positive epoch budget and 1–1800 MiB per part')
    entries, indexes, names = [],{},set()
    for run in map(Path.resolve,a.runs):
        if run.name in names:
            p.error('Run directory names must be distinct')
        names.add(run.name)
        files, checkpoints, index, run_id = files_for_run(run,a.epochs)
        indexes[run.name] = dict(run_id=run_id, sample_index=index)
        for path in files + (checkpoints if a.include_checkpoints else []):
            entries.append((path,f'{run.name}/{path.relative_to(run).as_posix()}'))
    max_bytes=a.part_mib*2**20
    chunks=[[]]
    used=0
    for path,name in entries:
        size=path.stat().st_size
        budget=size+10240
        if budget >= max_bytes:
            raise ValueError(f'{path} exceeds the requested part size')
        if used+budget >= max_bytes:
            chunks.append([])
            used=0
        chunks[-1].append((path,name,size))
        used+=budget
    a.output.mkdir(parents=True,exist_ok=False)
    assets=[]
    for number,items in enumerate(chunks,1):
        archive=a.output/f'surrogate-capture-{number:03d}.tar'
        staging=archive.with_suffix('.partial')
        members=[]
        with tarfile.open(staging,'w') as bundle:
            for path,name,size in items:
                members.append(dict(path=name,bytes=size,sha256=digest(path)))
                bundle.add(path,arcname=name,recursive=False)
        staging.replace(archive)
        assets.append(dict(name=archive.name,bytes=archive.stat().st_size,sha256=digest(archive),members=members))
    save(a.output/'CAPTURE_INDEX.json',dict(schema='surrogate_capture_bundle_v1',status='complete',
        epochs=a.epochs,runs=indexes,assets=assets,includes_checkpoints=a.include_checkpoints),json_format=True)
    print(a.output/'CAPTURE_INDEX.json')


if __name__=='__main__':
    main()
