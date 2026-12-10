"""Full OpenMoji 17.0.0; retains symbols/variants/duplicates and groups them for splitting."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import shutil
import urllib.error
import urllib.request
import time
import numpy as np
from PIL import Image, ImageOps
import prepare_openmoji as curated

ROOT=curated.ROOT
OLD=ROOT/'datasets/openmoji-17.0.0'
DATA=ROOT/'datasets/openmoji-17.0.0-full'
URL=curated.URL
STYLE=curated.STYLE
SEED=42
sha=curated.sha
dump=curated.dump

def download_row(m, download):
    code=m['hexcode']; path=DATA/'originals/png'/f'{code}.png'
    if path.exists(): return None
    existing=OLD/'originals/png'/path.name
    if existing.exists(): shutil.copyfile(existing,path); return None
    if not download: raise RuntimeError(f'Missing cached original {code}; rerun with --download')
    for attempt in range(4):
        try:
            raw=urllib.request.urlopen(URL+f'color/618x618/{code}.png',timeout=40).read()
            tmp=path.with_suffix('.download'); tmp.write_bytes(raw); tmp.replace(path)
            return None
        except urllib.error.HTTPError as error:
            if error.code in (404,410):
                return {'id':code,'reason':'missing_upstream_asset','http_status':error.code}
            if attempt==3: raise
        except (OSError,TimeoutError):
            if attempt==3: raise
        time.sleep(attempt+1)

def base_key(m):
    code=m.get('skintone_base_hexcode') or m['hexcode']
    return '-'.join(x for x in code.split('-') if x not in {'FE0F','1F3FB','1F3FC','1F3FD','1F3FE','1F3FF'})

def annotation_key(m):
    # Remove explicit tone qualifiers, then use the existing gender/color/direction family policy.
    s=re.sub(r'(?:light|medium-light|medium|medium-dark|dark) skin tone','',m['annotation'].lower())
    return curated.family(s)

def assign_splits(records, edges, pilot_ids):
    parent={r['id']:r['id'] for r in records}
    def find(a):
        while parent[a]!=a: parent[a]=parent[parent[a]]; a=parent[a]
        return a
    def union(a,b):
        a,b=find(a),find(b); parent[max(a,b)]=min(a,b)
    keys={}
    for r in records:
        for key in [('code',r['base_family']),('annotation',r['family']),('pixels',r['pixel_sha256'])]:
            if key in keys: union(r['id'],keys[key])
            keys[key]=r['id']
    for edge in edges: union(edge['a'],edge['b'])
    groups=defaultdict(list)
    for r in records:
        r['split_group']=find(r['id']); groups[r['split_group']].append(r)
    pinned={r['split_group'] for r in records if r['id'] in pilot_ids}
    target=round(len(records)*.1)
    # Deterministic subset-sum of indivisible unpinned families: closest possible size to 10%.
    options=sorted((g for g in groups if g not in pinned),key=lambda g:hashlib.sha256(f'{SEED}:{g}'.encode()).hexdigest())
    reachable={0:None}
    for gid in options:
        size=len(groups[gid])
        for total in sorted(list(reachable),reverse=True):
            new=total+size
            if new<=target and new not in reachable: reachable[new]=(total,gid)
    count=max(reachable)
    validation_groups=set()
    while count:
        count,gid=reachable[count]; validation_groups.add(gid)
    for r in records: r['split']='validation' if r['split_group'] in validation_groups else 'train'
    return {'target_validation':target,'actual_validation':sum(r['split']=='validation' for r in records),
            'family_count':len(groups),'pinned_pilot_families':len(pinned),'largest_family':max(map(len,groups.values()))}

def prepare(download):
    for folder in ('originals/png','images','manifests','visualizations'): (DATA/folder).mkdir(parents=True,exist_ok=True)
    # Preserve the established curated dataset; reuse bytes without editing its files.
    for name, source in [('originals/openmoji.json',OLD/'originals/openmoji.json'),('LICENSE.txt',OLD/'LICENSE.txt')]:
        dest=DATA/name
        if not dest.exists(): shutil.copyfile(source,dest)
        elif sha(dest)!=sha(source): raise RuntimeError(f'Existing source changed: {dest}')
    metadata=json.loads((DATA/'originals/openmoji.json').read_text())
    assert len({m['hexcode'] for m in metadata})==len(metadata)
    assert all(re.fullmatch(r'[0-9A-F]+(?:-[0-9A-F]+)*',m['hexcode']) for m in metadata)
    print(f'Inspecting all {len(metadata)} entries; no category filtering.',flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        failures=list(pool.map(lambda m:download_row(m,download),metadata))
    excluded=[x for x in failures if x]; missing={x['id'] for x in excluded}
    records=[]; features=[]; edges=[]
    for m in sorted(metadata,key=lambda m:m['hexcode']):
        code=m['hexcode']
        if code in missing: continue
        src=DATA/'originals/png'/f'{code}.png'
        try:
            if not isinstance(m['annotation'],str) or not m['annotation'].strip(): raise ValueError('Empty annotation')
            with Image.open(src) as im:
                im.load(); im=im.convert('RGBA')
                white=Image.new('RGBA',im.size,'white'); white.alpha_composite(im)
                rgb=ImageOps.pad(white.convert('RGB'),(512,512),method=Image.Resampling.LANCZOS,color='white')
            ph,thumb=curated.feature(rgb)
        except (OSError,ValueError) as error:
            excluded.append({'id':code,'reason':'corrupt_or_unusable','error':str(error),'source_sha256':sha(src)})
            continue
        for previous,prevhash,prevthumb in features:
            distance=(ph^prevhash).bit_count()
            if distance<=8:
                mae=float(np.abs(thumb-prevthumb).mean())
                if mae<=12: edges.append({'a':code,'b':previous,'phash_hamming':distance,'crop_rgb_mae':mae})
        features.append((code,ph,thumb))
        path=DATA/'images'/f'{code}.png'; rgb.save(path)
        records.append({'id':code,'annotation':m['annotation'],'description':m['annotation'],
                        'caption':f'{m["annotation"]}, {STYLE}','category':m['group'],'subcategory':m['subgroups'],
                        'base_family':base_key(m),'family':annotation_key(m),
                        'image':f'images/{code}.png','original':f'originals/png/{code}.png',
                        'source_url':URL+f'color/618x618/{code}.png','release':'17.0.0','license':'CC-BY-SA-4.0',
                        'author':m['openmoji_author'],'original_sha256':sha(src),'image_sha256':sha(path),
                        'pixel_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),'phash':f'{ph:016x}','metadata':m})
    pilot_old=[json.loads(s) for s in (OLD/'manifests/pilot_train.jsonl').read_text().splitlines()]
    oldids={r['id'] for r in pilot_old}
    split_info=assign_splits(records,edges,oldids)
    byid={r['id']:r for r in records}
    pilot=[byid[r['id']] for r in pilot_old if r['id'] in byid]
    if len(pilot)<len(pilot_old):
        extras=curated.balanced([r for r in records if r['split']=='train' and r['id'] not in oldids],len(pilot_old)-len(pilot))
        pilot.extend(extras)
    train=[r for r in records if r['split']=='train']; val=[r for r in records if r['split']=='validation']
    for name,rows in [('all',records),('train',train),('validation',val),('pilot_train',pilot)]:
        (DATA/'manifests'/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    curated_ids={json.loads(s)['id'] for s in (OLD/'manifests/all.jsonl').read_text().splitlines()}
    for name,rows in [('curated_all',[r for r in records if r['id'] in curated_ids]),('curated_train',[r for r in train if r['id'] in curated_ids]),('curated_validation',[r for r in val if r['id'] in curated_ids])]:
        (DATA/'manifests'/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    dump(DATA/'exclusions.json',excluded); dump(DATA/'near_duplicate_pairs.json',edges)
    pixel_counts=Counter(r['pixel_sha256'] for r in records)
    report={'release':'17.0.0','metadata_entries':len(metadata),'valid':len(records),'excluded':len(excluded),
            'train':len(train),'validation':len(val),'pilot':len(pilot),'pilot_ids_preserved':len(oldids&set(byid)),
            'pilot_ids_missing':sorted(oldids-set(byid)),'seed':SEED,'split':split_info,
            'exact_duplicate_groups':sum(n>1 for n in pixel_counts.values()),
            'exact_duplicate_extra_entries_retained':sum(n-1 for n in pixel_counts.values()),'near_duplicate_links':len(edges),
            'category_distribution':{name:dict(Counter(r['category'] for r in rows)) for name,rows in [('all',records),('train',train),('validation',val),('pilot',pilot)]},
            'metadata_sha256':sha(DATA/'originals/openmoji.json'),'script_sha256':sha(Path(__file__)),
            'curated_helper_sha256':sha(Path(curated.__file__)),
            'software':{'python':platform.python_version(),'Pillow':version('Pillow'),'numpy':version('numpy')}}
    dump(DATA/'report.json',report)
    # The original rendering helper supports arbitrary roots; only this process-local variable changes.
    curated.DATA=DATA
    curated.sheet(train,'train.png'); curated.sheet(val,'validation.png'); curated.sheet(pilot,'pilot_train.png')
    curated.dump(DATA/'sample_pairs.json',curated.balanced(records,24))
    (DATA/'ATTRIBUTION.md').write_text('# OpenMoji 17.0.0 full collection\n\nEmojis designed by [OpenMoji](https://openmoji.org/), HfG Schwäbisch Gmünd and contributors. License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); see LICENSE.txt. Originals and metadata are unchanged. Derived RGB images and contact sheets retain attribution. Processing: white alpha compositing, aspect-preserving 512px Lanczos resize/padding, annotation-based captions and grouped splits. Authors, original source URLs and checksums are recorded per example. Legitimate flags, symbols, variants and duplicate designs are retained.\n')
    print(json.dumps(report,indent=2),flush=True)

def validate():
    rows=[json.loads(s) for s in (DATA/'manifests/all.jsonl').read_text().splitlines()]
    byid={r['id']:r for r in rows}; assert len(byid)==len(rows)
    groups={}; keys={}
    for r in rows:
        assert r['caption']==f'{r["metadata"]["annotation"]}, {STYLE}'
        assert sha(DATA/r['image'])==r['image_sha256'] and sha(DATA/r['original'])==r['original_sha256']
        with Image.open(DATA/r['image']) as im:
            assert im.size==(512,512) and im.mode=='RGB'
            assert hashlib.sha256(im.tobytes()).hexdigest()==r['pixel_sha256']
        assert groups.setdefault(r['split_group'],r['split'])==r['split']
        for key in [('base',r['base_family']),('annotation',r['family']),('pixels',r['pixel_sha256'])]:
            assert keys.setdefault(key,r['split_group'])==r['split_group']
    for edge in json.loads((DATA/'near_duplicate_pairs.json').read_text()):
        assert byid[edge['a']]['split_group']==byid[edge['b']]['split_group']
    subsets={}
    for name in ('train','validation','pilot_train'):
        subset=[json.loads(s) for s in (DATA/'manifests'/f'{name}.jsonl').read_text().splitlines()]
        subsets[name]={r['id'] for r in subset}
        assert len(subsets[name])==len(subset)
        assert all(r==byid[r['id']] and r['split']==('train' if name=='pilot_train' else name) for r in subset)
    assert not subsets['train']&subsets['validation']
    assert subsets['train']|subsets['validation']==set(byid)
    assert subsets['pilot_train']<=subsets['train'] and len(subsets['pilot_train'])==192
    oldids={json.loads(s)['id'] for s in (OLD/'manifests/pilot_train.jsonl').read_text().splitlines()}
    assert oldids&set(byid)<=subsets['pilot_train']
    metadata=json.loads((DATA/'originals/openmoji.json').read_text())
    excluded=json.loads((DATA/'exclusions.json').read_text()); excluded_ids={r['id'] for r in excluded}
    assert set(byid).isdisjoint(excluded_ids)
    assert set(byid)|excluded_ids=={m['hexcode'] for m in metadata}
    assert len(list((DATA/'images').glob('*.png')))==len(rows)
    report=json.loads((DATA/'report.json').read_text())
    assert report['valid']==len(rows) and report['excluded']==len(excluded)
    assert report['train']==len(subsets['train']) and report['validation']==len(subsets['validation'])
    assert report['split']['actual_validation']==len(subsets['validation'])
    assert report['split']['actual_validation']==round(len(rows)*.1)
    curated_ids={json.loads(s)['id'] for s in (OLD/'manifests/all.jsonl').read_text().splitlines()}
    for name,split in [('curated_all',None),('curated_train','train'),('curated_validation','validation')]:
        selected=[json.loads(s) for s in (DATA/'manifests'/f'{name}.jsonl').read_text().splitlines()]
        expected=[r for r in rows if r['id'] in curated_ids and (split is None or r['split']==split)]
        assert selected==expected
    print(f'Validated {len(rows)} full-collection entries, source/image hashes, captions, complete accounting, all related-group isolation and 192 training pilot IDs.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--download',action='store_true'); p.add_argument('--validate-only',action='store_true'); args=p.parse_args()
    if not args.validate_only: prepare(args.download)
    validate()
