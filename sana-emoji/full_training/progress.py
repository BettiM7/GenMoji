"""Read-only progress summary; does not import or load the model."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs/openmoji_full_rank4_epoch1_v1'
cache=RUN/'feature_cache'
text=len(list(cache.glob('*.text.safetensors')))
complete=sum(not p.name.endswith('.text.safetensors') for p in cache.glob('*.safetensors'))
log=RUN/'loss.jsonl'
rows=log.read_text().splitlines() if log.exists() else []
last=json.loads(rows[-1]) if rows else None
valid=[]
for p in sorted((RUN/'validation').glob('step_*.json')):
 r=json.loads(p.read_text());valid.append({'step':r['step'],'mean_loss':r['mean_loss']})
print(json.dumps({'new_text_features':text,'complete_features':complete,'optimizer_updates':len(rows),'latest_step':last,'validation':valid}))
