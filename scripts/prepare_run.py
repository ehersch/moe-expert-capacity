"""Create matched initial banks and portable configs; never start training."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import torch
    from looped_moe.capacity_replication import configuration
    from looped_moe.screening import backbone_state,fingerprint
    from looped_moe.train import build_model
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    parser.add_argument('--data-root',type=Path,default=ROOT/'data/five-domain')
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=False)
    recipe=json.loads((ROOT/'configs/capacity_replication.json').read_text());recipe['seeds']=[args.seed]
    base=json.loads((ROOT/'configs/expertogenesis.json').read_text());torch.set_num_threads(4)
    torch.manual_seed(args.seed);common=build_model(base['model']).state_dict()
    reference=fingerprint(backbone_state(common));initial_files={};identities={}
    for name in recipe['variants']:
        c=configuration(base,recipe,args.seed,name,args.data_root.resolve(),output/name)
        if args.seed==42:
            # The original seed used the final four IDs; seeds 43/44 counterbalance IDs.
            c['replication'].update(paired_large_expert_ids=[12,13,14,15],paired_shared_expert_id=12)
            if name in ['mixed','shared_large']:c['model']['expert_hidden_dims']=[512]*12+[1024]*4
            if name=='shared_large':c['model']['shared_expert_ids']=[12]
        c['training']['max_runtime_seconds']=3300
        torch.manual_seed(args.seed);model=build_model(c['model']);state=model.state_dict()
        for key,value in common.items():
            if key in state and state[key].shape==value.shape:state[key]=value.clone()
        model.load_state_dict(state);digest=fingerprint(state)
        if fingerprint(backbone_state(state))!=reference:raise ValueError('Backbone mismatch')
        if digest not in initial_files:
            path=output/f'{name}-initial.pt';torch.save(state,path);initial_files[digest]=path
        c['training'].update(initial_weights=str(initial_files[digest]),expected_initial_sha256=digest)
        (output/f'{name}-config.json').write_text(json.dumps(c,indent=2)+'\n')
        identities[name]=dict(parameters=model.parameter_counts(),initial_sha256=digest)
        del model,state
    if identities['mixed']['initial_sha256']!=identities['shared_large']['initial_sha256']:
        raise ValueError('Mixed/shared banks differ')
    (output/'identity.json').write_text(json.dumps(identities,indent=2)+'\n')
    print(f'Prepared four configs and matched weights in {output}. No training started.')


if __name__=='__main__':main()
