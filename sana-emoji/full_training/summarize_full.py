"""Verify completed full epoch and emit measured summary, CSV and review assets."""
from pathlib import Path
import json,csv,hashlib,statistics,sys,shutil
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'sana-emoji/full_training'))
from train_full import plan,sample_for_step
RUN=ROOT/'sana-emoji/full_training/runs/openmoji_full_rank4_epoch1_v1'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    import torch
    from PIL import Image
    cfg,rows,_,fingerprint=plan(ROOT/'sana-emoji/full_training/full_config.yaml')
    assert json.loads((RUN/'run.json').read_text())['fingerprint']==fingerprint
    data=[json.loads(s) for s in (RUN/'loss.jsonl').read_text().splitlines()]
    assert [m['step'] for m in data]==list(range(1,4046))
    assert len({m['id'] for m in data})==4045
    assert all(m['id']==sample_for_step(rows,m['step']-1,42)['id'] for m in data)
    held={r['id'] for r in json.loads((ROOT/'sana-emoji/full_training/validation_selection.json').read_text())}
    assert not held&{m['id'] for m in data}
    checkpoints=[]
    for step in [1000,2000,3000,4045]:
        cp=RUN/f'checkpoints/step_{step:06d}'
        hashes=json.loads((cp/'checksums.json').read_text());assert all(sha(cp/n)==h for n,h in hashes.items())
        state=torch.load(cp/'state.pt',map_location='cpu',weights_only=False)
        assert state['step']==state['data_position']==step
        assert all(int(s['step'])==step for s in state['optimizer']['state'].values())
        checkpoints.append({'step':step,'adapter_sha256':sha(cp/'adapter/pytorch_lora_weights.safetensors'),'global_and_optimizer_counters_verified':True})
    protected=json.loads((ROOT/'sana-emoji/full_training/preservation_hashes.json').read_text());assert all(sha(ROOT/p)==h for p,h in protected.items())
    rec=RUN/'experiment_records';rec.mkdir(exist_ok=True)
    with (rec/'training_metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    validation=[json.loads(p.read_text()) for p in sorted((RUN/'validation').glob('step_*.json'))]
    assert [r['step'] for r in validation]==[0,1000,2000,3000,4045]
    assert all(len(r['examples'])==32 for r in validation)
    assert all([(r['id'],r['timestep'],r['sigma']) for r in v['examples']]==[(r['id'],r['timestep'],r['sigma']) for r in validation[0]['examples']] for v in validation)
    comparison=RUN/'development_comparison';images=[];noise=set()
    for step in [0,1000,2000,3000,4045]:
        for i in range(1,7):
            path=comparison/f'step_{step:06d}/dev_{i:02d}.png';m=json.loads(path.with_suffix('.json').read_text())
            assert sha(path)==m['image_sha256'] and m['steps']==20 and m['guidance_scale']==4.5 and m['seed']==42
            with Image.open(path) as im:assert im.mode=='RGB' and im.size==(512,512)
            noise.add(m['initial_noise_sha256']);images.append(m)
    assert len(noise)==1
    review=RUN/'human_review';review.mkdir(exist_ok=True)
    mapping=json.loads((ROOT/'sana-emoji/full_training/human_review_key.json').read_text())
    for r in mapping:shutil.copyfile(comparison/f'step_{r["step"]:06d}/{r["prompt_id"]}.png',review/f'{r["review_id"]}.png')
    shutil.copyfile(ROOT/'sana-emoji/full_training/human_review_worksheet.csv',review/'worksheet.csv')
    shutil.copyfile(ROOT/'sana-emoji/full_training/openmoji_style_references.png',review/'real_openmoji_references.png')
    shutil.copyfile(ROOT/'sana-emoji/full_training/human_adherence_worksheet.csv',review/'adherence_worksheet.csv')
    shutil.copyfile(ROOT/'sana-emoji/full_training/STYLE_REFERENCE_LICENSE.txt',review/'LICENSE.txt')
    shutil.copyfile(ROOT/'sana-emoji/full_training/STYLE_REFERENCE_ATTRIBUTION.md',review/'ATTRIBUTION.md')
    summary={'optimizer_updates':len(data),'unique_training_images':len({m['id'] for m in data}),'epochs':1,'training_mean_loss':statistics.mean(m['loss'] for m in data),'mean_training_step_seconds':statistics.mean(m['seconds'] for m in data),'sum_training_step_seconds':sum(m['seconds'] for m in data),'max_gradient_norm':max(m['gradient_norm'] for m in data),'sampled_peak_mps_driver_bytes':max(m['peak_driver_bytes'] for m in data),'runtime':json.loads((RUN/'stage_004045.json').read_text()),'validation_losses':[{'step':v['step'],'mean_loss':v['mean_loss']} for v in validation],'checkpoints':checkpoints,'protected_files_unchanged':len(protected),'development_images':len(images),'mean_inference_seconds':statistics.mean(m['runtime_seconds'] for m in images),'shared_initial_noise_sha256':list(noise)[0],'human_scores':'not collected; blank worksheet supplied'}
    (rec/'full_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
