"""Verify the frozen release using only the Python standard library."""
from pathlib import Path
import json, hashlib, statistics as st, sys

root=Path(__file__).resolve().parent
def read(p):return json.loads((root/p).read_text(encoding='utf-8'))
manifest=read('evidence/manifest.json')
errors=[]
for item in manifest['files']:
    f=root/item['path']
    if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=item['sha256']:
        errors.append('Missing or changed: '+item['path'])
assert not errors,'\n'.join(errors)
a=read('evidence/E1_frontend/aggregate.json')
for res,vs in a.items():
    for v,ms in vs.items():
        for key,entry in ms.items():
            raw=[read(f'evidence/E1_frontend/rounds/round_{i:02}.json')['results'][res][v][key] for i in range(1,6)]
            assert abs(st.median(raw)-entry['median_across_rounds'])<1e-9
b=read('evidence/E2_backend_compare/results.json')
for res,d in b['timings'].items():
    for v,rs in d['samples_by_round'].items():
        for col,expected in enumerate(d['medians'][v]):
            assert abs(st.median(st.median(x[col] for x in r) for r in rs)-expected)<1e-9
for res in ['1080p','4k']:
    d=read(f'evidence/E3_factorial/results_{res}.json')
    for mode in ['with_encode','no_encode']:
        rows=[read(f'evidence/E3_factorial/rounds/{res}_{mode}_round{i:02}.json') for i in range(1,5)]
        for cell in ['orig_1x1','orig_2x2','opt_1x1','opt_2x2']:
            assert abs(st.median(r['results'][cell]['seconds'] for r in rows)-d['summary'][mode]['median_seconds'][cell])<1e-9
    ref=(root/f'evidence/E3_factorial/hashes/{res}_orig_1x1.txt').read_text().splitlines()
    assert len(ref)==1800
    for cell in ['orig_2x2','opt_1x1','opt_2x2']:
        assert (root/f'evidence/E3_factorial/hashes/{res}_{cell}.txt').read_text().splitlines()==ref
e5=read('evidence/E5_whole_chain/results.json')
assert e5['all_checks_pass']
for res,d in e5['benchmarks'].items():
    for mode,metrics in d['summary'].items():
        for metric,entry in metrics.items():
            vals=[r['values'][mode][metric] for r in d['rounds']]
            assert len(vals)==8 and abs(st.median(vals)-entry['median'])<1e-9
            assert abs(d['summary']['original'][metric]['median']/entry['median']-entry['speedup_vs_original'])<1e-9
for frames in e5['checks'].values():
    for frame in frames:
        for stages in frame['comparisons'].values():assert all(v==0 for v in stages.values())
print(f'PASS: {len(manifest["files"])} file identities; E1/E2/E3/E5 statistics; E5 stage equality; eight 1800-frame hash lists.')
print('This checks archived evidence. It does not rerun CUDA, re-decode videos, or establish new performance results.')
