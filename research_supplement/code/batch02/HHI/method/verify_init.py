"""E1 state fingerprints and RNG invariance at the actual training entry point."""
import torch
from arm_models import install
from audit_f import KIT,sha,need,read
from bench_e import fingerprint

def initialize_and_check(model,seed,weights,loader,device):
    lock=read(KIT/"training_lock.json")
    for n,h in lock['E1_code'].items():
        need(sha(KIT/n)==h,'Changed E1 module or optimizer source '+n)
    count=loader(model,weights)
    need(count==lock['COCO_loaded'] and sha(weights)==lock['B_shared_training_config']['coco_sha256'],'COCO mismatch')
    init=fingerprint(model)
    expected=(lock['E1_shared_initialization'][str(seed)] if device=='cuda'
              else lock['E1_CPU_shared_initialization'].get(str(seed)))
    if expected:
        need(init==expected,f'Base state differs from E1 S{seed} on {device}: {init}')
    st=torch.get_rng_state().clone()
    cu=torch.cuda.get_rng_state().clone() if device=='cuda' else None
    mod=install(model,"E1",seed)
    need(torch.equal(st,torch.get_rng_state()) and (cu is None or torch.equal(cu,torch.cuda.get_rng_state())), 'RNG changed')
    need(not hasattr(model,'pcas') and model.backbone.stages[0].mlce is mod,'Wrong model')
    need(abs(mod.alpha.item()-.1)<1e-7,'Wrong initial alpha')
    return dict(shared_state_sha256=init,mlce_sha256=fingerprint(mod),full_initial_sha256=fingerprint(model),
                coco_entries=count,initial_alpha=mod.alpha.item(),rng_unchanged=True,
                parameters=sum(p.numel() for p in model.parameters()),model_path='E1',data_path=None)
