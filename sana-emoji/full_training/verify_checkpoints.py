"""Restore retained training states on MPS, without forward/backward or updates."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'sana-emoji/full_training'))
sys.path.insert(0,str(ROOT/'sana-emoji/feasibility/vendor'))
import torch
from diffusers import SanaTransformer2DModel
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
from train_full import plan,sample_for_step,sha

def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def main():
    if not torch.backends.mps.is_available():raise RuntimeError('MPS required')
    cfg,rows,identity,fingerprint=plan(ROOT/'sana-emoji/full_training/full_config.yaml')
    run=ROOT/cfg['output_dir']
    if (run/'.running').exists():raise RuntimeError('Training is still active')
    assert json.loads((run/'run.json').read_text())['fingerprint']==fingerprint
    model=SanaTransformer2DModel.from_pretrained(cfg['model_id'],revision=cfg['revision'],subfolder='transformer',variant='fp16',torch_dtype=torch.float32,local_files_only=True).to('mps')
    model.requires_grad_(False);results=[]
    for step in [1000,2000,3000,4045]:
        start=time.perf_counter();cp=run/f'checkpoints/step_{step:06d}'
        hashes=json.loads((cp/'checksums.json').read_text());assert all(sha(cp/n)==h for n,h in hashes.items())
        state=torch.load(cp/'state.pt',map_location='cpu',weights_only=False)
        assert state['step']==state['data_position']==step
        assert state['next_sample_id']==sample_for_step(rows,step,42)['id']
        model.add_adapter(LoraConfig(r=4,lora_alpha=4,init_lora_weights='gaussian',target_modules=['to_q','to_k','to_v']))
        saved={k.removeprefix('transformer.'):v for k,v in load_file(cp/'adapter/pytorch_lora_weights.safetensors').items()}
        set_peft_model_state_dict(model,saved)
        assert equal(get_peft_model_state_dict(model),saved)
        params=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=1e-4,foreach=False)
        optimizer.load_state_dict(state['optimizer']);assert equal(optimizer.state_dict(),state['optimizer'])
        assert all(int(s['step'])==step for s in optimizer.state_dict()['state'].values())
        noise=torch.Generator(device='cpu');noise.set_state(state['noise_rng'])
        torch.set_rng_state(state['cpu_rng']);torch.mps.set_rng_state(state['mps_rng'])
        assert torch.equal(torch.get_rng_state(),state['cpu_rng']) and torch.equal(torch.mps.get_rng_state(),state['mps_rng']) and torch.equal(noise.get_state(),state['noise_rng'])
        results.append({'step':step,'checksums':True,'adapter_exact':True,'optimizer_exact':True,'cpu_mps_noise_rng_exact':True,'data_position':step,'next_sample_id':state['next_sample_id'],'optimizer_updates_performed':0,'seconds':time.perf_counter()-start})
        model.delete_adapters('default');del optimizer,params,state,saved
    (run/'checkpoint_resume_checks.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
