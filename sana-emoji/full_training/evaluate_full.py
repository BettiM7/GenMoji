"""Fixed development comparisons, outside the shared final benchmark. No training."""
import gc
import hashlib
import json
from pathlib import Path
import sys
import textwrap
import time
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'sana-emoji/full_training/runs/openmoji_full_rank4_epoch1_v1'
OUT=RUN/'development_comparison'
CASES=[0,1000,2000,3000,4045]
STYLE='flat vector emoji style, simple shapes, clean outlines, white background'
CONTENTS=[('simple','A smiling pear'),('simple','A cheerful teapot'),
 ('attributes','A sleepy red panda wearing a blue scarf'),('attributes','A worried purple suitcase with yellow boots'),
 ('relationships','A small fox handing a blue balloon to a smiling turtle'),
 ('relationships','A friendly toaster reading a map beside a green bicycle')]

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    import os
    if (RUN/'.running').exists(): raise RuntimeError('Wait until training stops')
    sys.path.insert(0,str(ROOT/'sana-emoji/feasibility/vendor'))
    import torch
    from diffusers import SanaPipeline
    from peft.utils import get_peft_model_state_dict
    from PIL import Image,ImageDraw
    import yaml
    if not torch.backends.mps.is_available(): raise RuntimeError('MPS required')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0')!='0' or any(k in os.environ for k in ('PYTORCH_MPS_HIGH_WATERMARK_RATIO','PYTORCH_MPS_LOW_WATERMARK_RATIO')): raise RuntimeError('Default MPS limits and no CPU operator fallback required')
    cfg=yaml.safe_load((ROOT/'sana-emoji/full_training/full_config.yaml').read_text())
    prompts=[{'id':f'dev_{i+1:02d}','category':c,'content':s,'prompt':s+', '+STYLE} for i,(c,s) in enumerate(CONTENTS)]
    benchmark=json.loads((ROOT/'shared/prompts.json').read_text())['prompts']
    if any(p['prompt'] in {b['prompt'] for b in benchmark} for p in prompts): raise RuntimeError('Exact final benchmark overlap')
    OUT.mkdir(parents=True,exist_ok=True)
    plan={'prompts':prompts,'steps':20,'guidance_scale':4.5,'seed':42,'resolution':[512,512],'dtype':'float32','checkpoints':CASES,'note':'Development set; no final benchmark modification. Prompt tuning prohibited during this comparison.'}
    pp=OUT/'development_prompts.json'
    if pp.exists() and json.loads(pp.read_text())!=plan: raise RuntimeError('Existing development plan conflicts')
    pp.write_text(json.dumps(plan,indent=2)+'\n')
    all_complete=True
    for step in CASES:
        for p in prompts:
            path=OUT/f'step_{step:06d}'/f'{p["id"]}.png';meta=path.with_suffix('.json')
            if not path.exists() or not meta.exists(): all_complete=False
            else:
                record=json.loads(meta.read_text())
                if record['image_sha256']!=digest(path) or record['prompt']!=p['prompt']: raise RuntimeError('Conflicting/corrupt existing output')
    if not all_complete:
        pipe=SanaPipeline.from_pretrained(cfg['model_id'],revision=cfg['revision'],variant='fp16',torch_dtype=torch.float32,local_files_only=True)
        pipe.text_encoder.to('mps',dtype=torch.float32)
        embeddings={}
        for p in prompts:
            with torch.no_grad():
                tensors=pipe.encode_prompt(p['prompt'],do_classifier_free_guidance=True,device='mps',max_sequence_length=300)
            embeddings[p['id']]=tuple(t.cpu() for t in tensors)
        pipe.text_encoder.to('cpu');pipe.text_encoder=None;gc.collect();torch.mps.empty_cache()
        pipe.transformer.to('mps');pipe.vae.to('mps')
        shape=(1,pipe.transformer.config.in_channels,512//pipe.vae_scale_factor,512//pipe.vae_scale_factor)
        noise=torch.randn(shape,generator=torch.Generator(device='cpu').manual_seed(42),dtype=torch.float32)
        noise_sha=hashlib.sha256(noise.numpy().tobytes()).hexdigest()
        torch.save(noise,OUT/'initial_noise_seed42.pt')
        for step in CASES:
            folder=OUT/f'step_{step:06d}';folder.mkdir(exist_ok=True)
            adapter=None
            if step:
                adapter=RUN/f'checkpoints/step_{step:06d}/adapter/pytorch_lora_weights.safetensors'
                pipe.load_lora_weights(adapter.parent,weight_name=adapter.name,adapter_name=f'step_{step}',local_files_only=True)
                from safetensors.torch import load_file
                saved={k.removeprefix('transformer.'):v for k,v in load_file(adapter).items()}
                actual=get_peft_model_state_dict(pipe.transformer,adapter_name=f'step_{step}')
                assert set(saved)==set(actual) and all(torch.equal(v,actual[k].detach().cpu()) for k,v in saved.items())
            for p in prompts:
                path=folder/f'{p["id"]}.png'
                if path.exists() and path.with_suffix('.json').exists(): continue
                emb,mask,neg,negmask=embeddings[p['id']]
                torch.mps.synchronize();start=time.perf_counter()
                with torch.inference_mode():
                    image=pipe(negative_prompt=None,prompt_embeds=emb.to('mps'),prompt_attention_mask=mask.to('mps'),negative_prompt_embeds=neg.to('mps'),negative_prompt_attention_mask=negmask.to('mps'),height=512,width=512,num_inference_steps=20,guidance_scale=4.5,latents=noise.clone().to('mps'),generator=torch.Generator(device='cpu').manual_seed(42)).images[0].convert('RGB')
                torch.mps.synchronize();elapsed=time.perf_counter()-start
                image.save(path)
                record={**p,'checkpoint_step':step,'adapter_sha256':digest(adapter) if adapter else None,'model':cfg['model_id'],'revision':cfg['revision'],'dtype':'float32','steps':20,'guidance_scale':4.5,'seed':42,'resolution':[512,512],'initial_noise_sha256':noise_sha,'runtime_seconds':elapsed,'scheduler':type(pipe.scheduler).__name__,'image_sha256':digest(path),'peak_driver_bytes_at_save':torch.mps.driver_allocated_memory()}
                path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
                print(f'step {step}, {p["id"]}: {elapsed:.2f}s',flush=True)
            if step: pipe.unload_lora_weights()
    canvas=Image.new('RGB',(5*256,len(prompts)*330+30),'white');draw=ImageDraw.Draw(canvas)
    for j,step in enumerate(CASES):draw.text((j*256+10,8),'Pretrained (0)' if step==0 else f'LoRA step {step}',fill='black')
    for i,p in enumerate(prompts):
        strip=Image.new('RGB',(5*512,600),'white');sd=ImageDraw.Draw(strip)
        for j,step in enumerate(CASES):
            path=OUT/f'step_{step:06d}'/f'{p["id"]}.png'
            with Image.open(path) as im:
                canvas.paste(im.resize((256,256)),(j*256,i*330+30));strip.paste(im,(j*512,0))
            draw.multiline_text((j*256+5,i*330+290),p['id']+'\n'+'\n'.join(textwrap.wrap(p['content'],38)),fill='black')
            sd.multiline_text((j*512+6,520),f'Step {step}\n'+'\n'.join(textwrap.wrap(p['content'],70)),fill='black')
        strip.save(OUT/f'{p["id"]}_comparison.png')
    canvas.save(OUT/'all_checkpoints_contact_sheet.png')

if __name__=='__main__':main()
