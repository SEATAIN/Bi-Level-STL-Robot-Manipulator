"""Two public workflows, sharing the same algorithm and native simulator."""
import argparse
import csv
import json
from pathlib import Path
import sys

from .backend import ROOT, REGISTRY, METHODS, prepare, config, load_weights, runner, sha, Viewer, new_cases


def clean(value):
    import numpy as np
    if isinstance(value, dict): return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not __import__('math').isfinite(value): return None
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def public_record(record):
    fields = ['trial','method','success','rho','clause_rho','allocation_seconds',
              'simulated_seconds','full_original_horizon','forbidden_near_contact_count',
              'maximum_payload_height_m','minimum_tcp_height_m','held_samples']
    result = {k:record[k] for k in fields if k in record}
    if not result.get('full_original_horizon'):
        result.update(success=None, rho=None, status='incomplete_prefix_not_an_STL_evaluation')
    else:
        result['status'] = 'complete'
    return clean(result)


def portable_training_sources(trainer):
    """Use checkout-relative source paths for both save and resume archives."""
    import hashlib
    import zipfile
    current={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'src').rglob('*')
             if p.is_file()and p.suffix in ('.py','.c')}
    if hasattr(trainer,'source_hashes'):trainer.source_hashes=current
    if hasattr(trainer,'sources'):trainer.sources=current
    if hasattr(trainer,'archive_sources'):
        def archive():
            key='portable_source_'+hashlib.sha256(json.dumps(current,sort_keys=True).encode()).hexdigest()+'/'
            with zipfile.ZipFile(trainer.output/'checkpoints.zip','a',zipfile.ZIP_DEFLATED)as z:
                if key+'manifest.json'in z.namelist():return
                for name in current:z.write(ROOT/name,key+name)
                z.writestr(key+'manifest.json',json.dumps(current,indent=2))
        trainer.archive_sources=archive


def one(args):
    prepare(args.scene, args.device)
    c = config(args.scene, args.config)
    if args.config and METHODS[args.method]!='low_only' and not args.model:
        raise ValueError('Custom configs require --model from your training output')
    cases = new_cases(args.scene,c) if args.config else json.loads((ROOT / REGISTRY[args.scene]['cases']).read_text())
    if not 0 <= args.trial < len(cases): raise ValueError('trial must be in 0..19')
    if args.output and (Path(args.output)/'result.json').exists():raise FileExistsError('Choose a new output directory')
    weights = load_weights(args.scene, args.method, args.model)
    viewer = Viewer(c['control_dt']) if args.viewer else None
    try:
        record, arrays = runner(args.scene)(c, weights, cases[args.trial], METHODS[args.method], steps=args.steps, observer=viewer)
    finally:
        if viewer: viewer.close()
    result = dict(scene=args.scene, **public_record(record))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.output:
        import numpy as np
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        if (output/'result.json').exists(): raise FileExistsError('Choose a new output directory')
        dump(output/'result.json', result)
        dump(output/'config.json', c)
        np.savez_compressed(output/'trace.npz', **arrays)


def evaluate(args):
    prepare(args.scene, args.device)
    c = config(args.scene,args.config)
    if args.config and any(METHODS[m]!='low_only' for m in args.methods)and not args.model:
        raise ValueError('Custom configs require --model from your training output')
    cases = (new_cases(args.scene,c) if args.config else json.loads((ROOT / REGISTRY[args.scene]['cases']).read_text()))[:args.trials]
    if not 1 <= args.trials <= 20: raise ValueError('trials must be 1..20')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()): raise FileExistsError('Choose an empty evaluation directory')
    dump(output/'config.json', c)
    dump(output/'cases.json', cases)
    records, summaries = [], {}
    for method in dict.fromkeys(METHODS[m] for m in args.methods):
        weights = load_weights(args.scene, method,args.model)
        for case in cases:
            viewer = Viewer(c['control_dt']) if args.viewer else None
            try:
                record, arrays = runner(args.scene)(c, weights, case, method, observer=viewer)
            finally:
                if viewer: viewer.close()
            record = public_record(record)
            assert record['full_original_horizon'] and record['rho'] is not None
            records.append(record)
            dump(output/'trials.json', records)
            if args.save_traces:
                import numpy as np
                destination=output/method;destination.mkdir(exist_ok=True)
                np.savez_compressed(destination/f"trial_{case['trial']:02d}.npz", **arrays)
            print(json.dumps(dict(scene=args.scene, **record), ensure_ascii=False), flush=True)
        values=[r for r in records if r['method']==method]
        successful=[r['rho'] for r in values if r['success']]
        rhos=[r['rho'] for r in values]
        summaries[method]=dict(trials=len(values),successes=len(successful),success_rate=len(successful)/len(values),
            rho_min=min(rhos),rho_mean=sum(rhos)/len(rhos),rho_max=max(rhos),
            successful_mean_rho=sum(successful)/len(successful) if successful else None)
        dump(output/'summary.json',dict(scene=args.scene,methods=summaries))
    with (output/'trials.csv').open('w',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=['trial','method','success','rho','simulated_seconds'])
        writer.writeheader();writer.writerows({k:r[k]for k in writer.fieldnames}for r in records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,3));ax.axis('off')
    rows=[[m,f"{v['successes']}/{v['trials']}",f"{v['success_rate']:.0%}",
        '—'if v['successful_mean_rho']is None else f"{v['successful_mean_rho']:.5f}"]for m,v in summaries.items()]
    tab=ax.table(cellText=rows,colLabels=['Method','Successful trials','Success rate','Mean STL rho (successful)'],cellLoc='center',loc='center')
    tab.auto_set_font_size(False);tab.set_fontsize(11);tab.scale(1,2)
    ax.set_title(REGISTRY[args.scene]['name']);fig.tight_layout();fig.savefig(output/'summary.png',dpi=180);plt.close(fig)


def train(args):
    prepare(args.scene, args.device)
    c = config(args.scene, args.config)
    if args.batch_size:
        if args.batch_size<1:raise ValueError('batch-size must be positive')
        c['tgpo']['batch_size']=args.batch_size
    if args.updates<1:raise ValueError('updates must be positive')
    if args.critic_warmup is not None and args.critic_warmup<0:raise ValueError('critic-warmup must be nonnegative')
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    if not args.resume and any(output.iterdir()): raise FileExistsError('Use a new directory or --resume')
    if args.scene=='reach_avoid':
        from simulation_franka.reach_avoid.training import Trainer
    elif args.scene=='maze':
        from simulation_franka.maze.training import Trainer
    else:
        from simulation_franka.manipulation_training import ManipulationTrainer as Trainer
    trainer=Trainer(c,output,seed=args.seed)
    # Use checkout-relative source hashes for checkpoint consistency.
    portable_training_sources(trainer)
    if args.resume:
        if not (output/'checkpoint.msgpack').exists(): raise FileNotFoundError('No training checkpoint to resume')
        trainer.restore()
    elif args.critic_warmup is not None:
        if hasattr(trainer,'pending_MC'):trainer.pending_MC=args.critic_warmup
        else:
            raise ValueError('--critic-warmup is currently supported by the motion templates only')
    dump(output/'config.json',c)
    dump(output/'initialization.json',dict(mode='resume' if args.resume else 'random_initialization',seed=args.seed,
        pretrained_model_loaded=False,scene_template=args.scene))
    for _ in range(args.updates):
        record=trainer.train_iteration()
        print(json.dumps(clean(record),ensure_ascii=False),flush=True)
    # Consistent export accepted by the same run command, without Adam state.
    from flax.serialization import msgpack_serialize, to_state_dict
    import numpy as np
    minimal=dict(actor={'params':to_state_dict(trainer.actor.params)},critic={'params':to_state_dict(trainer.critic.params)},
        elite_times=np.asarray(trainer.elite_times),elite_scores=np.asarray(trainer.elite_scores),iteration=int(trainer.iteration))
    (output/'policy.msgpack').write_bytes(msgpack_serialize(minimal))


def check(args):
    import ast
    checked=0
    for file in (ROOT/'src').rglob('*.py'):
        ast.parse(file.read_text(),filename=str(file));checked+=1
    from flax.serialization import msgpack_restore
    for scene,entry in REGISTRY.items():
        assert sha(ROOT/entry['model'])==entry['model_sha256']
        assert sha(ROOT/entry['config'])==entry['config_sha256']
        assert sha(ROOT/entry['cases'])==entry['cases_sha256']
        state=msgpack_restore((ROOT/entry['model']).read_bytes())
        assert set(state)=={'actor','critic','elite_times','elite_scores','iteration'}
        assert set(state['actor'])=={'params'} and set(state['critic'])=={'params'}
        cases=json.loads((ROOT/entry['cases']).read_text());assert len(cases)==20
        assert all(k in state for k in ('elite_times','elite_scores'))
    asset=ROOT/'src/simulation_franka/assets/panda'
    manifest=json.loads((asset/'source.json').read_text())
    for name,digest in manifest['sha256'].items(): assert sha(asset/name)==digest,name
    print(json.dumps(dict(status='PASS',python_files=checked,models=4,paired_cases_per_scene=20,
        model_and_asset_checksums=True,optimizer_states_excluded=True)))


def main(argv=None):
    parser=argparse.ArgumentParser(description='A Bi-Level Neural-guided Path Integral Framework for Real-Time Full-Horizon Signal Temporal Logic Tasks robot manipulator')
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('list',help='List the four supported scenes')
    commands.add_parser('check',help='Check model and asset checksums; no simulation')
    p=commands.add_parser('make-scene',help='Copy an editable training template')
    p.add_argument('--template',choices=[*REGISTRY,'starter'],required=True);p.add_argument('--output',required=True)
    for name in ('run','evaluate','train'):
        p=commands.add_parser(name)
        p.add_argument('--scene',choices=list(REGISTRY),required=True)
        p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
        if name=='evaluate':
            p.add_argument('--config');p.add_argument('--model')
            p.add_argument('--methods',choices=list(METHODS),nargs='+',default=['11','10','01'])
            p.add_argument('--trials',type=int,default=20);p.add_argument('--output',required=True)
            p.add_argument('--save-traces',action='store_true')
            p.add_argument('--viewer',action='store_true',help='Display each evaluation episode in a graphical window')
        else:
            p.add_argument('--config',help='Editable template JSON; default is the bundled preset')
            if name=='run':
                p.add_argument('--method',choices=list(METHODS),default='11');p.add_argument('--trial',type=int,default=0)
                p.add_argument('--model');p.add_argument('--steps',type=int,help='Incomplete simulation prefix; never a success evaluation')
                p.add_argument('--viewer',action='store_true');p.add_argument('--output')
            else:
                p.add_argument('--output',required=True);p.add_argument('--updates',type=int,default=10)
                p.add_argument('--seed',type=int,default=1007);p.add_argument('--batch-size',type=int)
                p.add_argument('--resume',action='store_true');p.add_argument('--critic-warmup',type=int)
    args=parser.parse_args(argv)
    try:
        if args.command=='list':
            for name,data in REGISTRY.items(): print(name+' | '+data['name'])
        elif args.command=='check':check(args)
        elif args.command=='make-scene':
            dest=Path(args.output).resolve()
            if dest.exists():raise FileExistsError(dest)
            if dest.is_relative_to(ROOT/'configs'):raise ValueError('Keep bundled configs read-only; use your own directory')
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((ROOT/f'examples/{args.template}.json').read_bytes())
            print(str(dest))
        elif args.command=='run':one(args)
        elif args.command=='evaluate':evaluate(args)
        elif args.command=='train':train(args)
    except KeyboardInterrupt:
        print('Stopped before completion; no success claim was recorded.',file=sys.stderr)
        raise SystemExit(130)
    except (ValueError,FileNotFoundError,FileExistsError)as exc:
        parser.error(str(exc))
