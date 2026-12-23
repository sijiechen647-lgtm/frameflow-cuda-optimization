"""E5: measure the complete single-frame CUDA chain in one controlled session.

Reuses exactly the CUDA source and launch shapes used in the E3 video harness.
Four configurations: original, only gray/horizontal changed (C64x2), only
vertical/Sobel changed (vert2+fast), and both. One stream and one reusable set
of intermediate buffers throughout. No video decoding/encoding or inter-frame
double buffering. Existing evidence is never overwritten.
"""
from pathlib import Path
import argparse, ast, datetime, hashlib, json, statistics as st, subprocess, time
import cupy as cp
import numpy as np
from abc_experiment import CUDA_SRC, gaussian_1d

ROOT=Path(__file__).resolve().parents[1]
MODES=['original','gray_h_only','vertical_sobel_only','combined']
ROUNDS=8
BATCH=64
WALL_SAMPLES=16
WARMUP=100

def gpu_state():
    r=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,utilization.gpu,temperature.gpu,clocks.sm,clocks.mem','--format=csv,noheader'],capture_output=True,text=True)
    return {'returncode':r.returncode,'csv':r.stdout.strip()}

class Chain:
    def __init__(self,w,h,fn):
        self.w,self.h,self.fn=w,h,fn
        self.stream=cp.cuda.Stream(non_blocking=True)
        self.block=(16,16);self.grid=((w+15)//16,(h+15)//16)
        self.wh=(np.int32(w),np.int32(h));self.five=np.int32(5)
        self.bgr=cp.empty((h,w,3),np.uint8)
        self.gray,self.blur,self.edge=[cp.empty((h,w),np.uint8) for _ in range(3)]
        self.tmp=cp.empty((h,w),np.float32)
        self.weights=cp.asarray(gaussian_1d(5,1.4))
        self.pin_in=np.ndarray((h,w,3),np.uint8,buffer=cp.cuda.alloc_pinned_memory(h*w*3))
        self.pin_out=np.ndarray((h,w),np.uint8,buffer=cp.cuda.alloc_pinned_memory(h*w))
        self.start,self.end=cp.cuda.Event(),cp.cuda.Event()
        cp.cuda.Stream.null.synchronize()

    def dispatch(self,mode,inp):
        def k(n,grid,block,args,sm=0):
            self.fn[n](grid,block,args,stream=self.stream,shared_mem=sm)
        if mode in ('gray_h_only','combined'):
            k('k_fused_gray_horizontal_shared',((self.w+63)//64,(self.h+1)//2),(64,2),
              (inp,self.gray,self.tmp,self.weights,self.five,*self.wh),544)
        else:
            k('k_bgr_to_gray',self.grid,self.block,(inp,self.gray,*self.wh))
            k('k_horizontal_shared',self.grid,self.block,(self.gray,self.tmp,self.weights,self.five,*self.wh),1280)
        if mode in ('vertical_sobel_only','combined'):
            k('vert2',(self.grid[0],(self.h+31)//32),self.block,(self.tmp,self.blur,self.weights,*self.wh))
            k('fast',self.grid,self.block,(self.blur,self.edge,*self.wh))
        else:
            k('k_vertical_shared',self.grid,self.block,(self.tmp,self.blur,self.weights,self.five,*self.wh),1280)
            k('k_sobel_naive',self.grid,self.block,(self.blur,self.edge,*self.wh))

    def snapshot(self,mode,inp):
        self.dispatch(mode,inp);self.stream.synchronize()
        return {n:getattr(self,n).get() for n in ['gray','tmp','blur','edge']}

    def compute_batch(self,mode,inputs):
        self.start.record(self.stream)
        for i in range(BATCH):self.dispatch(mode,inputs[i%len(inputs)])
        self.end.record(self.stream);self.end.synchronize()
        return float(cp.cuda.get_elapsed_time(self.start,self.end))/BATCH

    def transfer_wall(self,mode,frame):
        start=time.perf_counter()
        np.copyto(self.pin_in,frame)
        cp.cuda.runtime.memcpyAsync(self.bgr.data.ptr,self.pin_in.ctypes.data,self.pin_in.nbytes,1,self.stream.ptr)
        self.dispatch(mode,self.bgr)
        cp.cuda.runtime.memcpyAsync(self.pin_out.ctypes.data,self.edge.data.ptr,self.pin_out.nbytes,2,self.stream.ptr)
        self.stream.synchronize()
        return (time.perf_counter()-start)*1000

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'outputs'/('whole_chain_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')))
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    source=(ROOT/'scripts/backend_compare.py').read_text(encoding='utf-8')
    extra=next(ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXTRA' for t in n.targets))
    p=cp.cuda.nvrtc.createProgram(CUDA_SRC+extra,'whole_chain_e5',[],[])
    cp.cuda.nvrtc.compileProgram(p,['-arch=compute_89'])
    module=cp.cuda.function.Module();module.load(cp.cuda.nvrtc.getPTX(p));cp.cuda.nvrtc.destroyProgram(p)
    names=['k_bgr_to_gray','k_horizontal_shared','k_vertical_shared','k_sobel_naive','k_fused_gray_horizontal_shared','vert2','fast']
    fn={n:module.get_function(n) for n in names}
    result={'experiment':'E5 complete single-frame compute chain','created_at':datetime.datetime.now().astimezone().isoformat(),
       'environment':{'cupy':cp.__version__,'numpy':np.__version__,'runtime':cp.cuda.runtime.runtimeGetVersion(),'driver':cp.cuda.runtime.driverGetVersion(),'nvrtc':list(cp.cuda.nvrtc.getVersion()),'gpu_before':gpu_state()},
       'source_sha256':{'abc_CUDA_SRC':hashlib.sha256(CUDA_SRC.encode()).hexdigest(),'backend_EXTRA':hashlib.sha256(extra.encode()).hexdigest()},
       'protocol':{'ksize':5,'sigma':1.4,'compilation':['-arch=compute_89'],'default_fma':True,'modes':MODES,'rounds':ROUNDS,'compute_iterations_per_batch':BATCH,'wall_samples_per_round':WALL_SAMPLES,'warmup_per_mode':WARMUP,'inputs_per_benchmark_resolution':4,'seed_base':20261223,
       'compute_chain_event_ms':'CUDA event elapsed from before gray/fused-gray-H to after Sobel, divided by 64 serial chain executions; inputs resident on GPU; same single stream and intermediate buffers; no H2D/D2H/codecs; includes any device idle gaps between host launches',
       'transfer_wall_ms':'host clock for one frame: np.copyto to pinned input + H2D + full chain + D2H to pinned output + stream synchronize; no codecs; no stage events',
       'statistics':'compute: median of 8 per-round batch means; wall: median of 8 per-round sample medians; ranges are across round summaries; balanced cyclic order',
       'input':'four fixed random uint8 BGR frames per benchmark resolution; independent of historical video inputs',
       'validation':'gray/tmp/blur/edge exact comparison against original GPU chain on each tested input; no new independent CPU oracle'},'checks':{},'benchmarks':{}}
    def save(): (args.out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for w,h in [(1,1),(7,9),(33,35),(641,481),(1919,1081),(1920,1080),(3840,2160)]:
        key=f'{w}x{h}';bench=w in (1920,3840);nframe=4 if bench else 1
        rng=np.random.default_rng(20261223+w+h)
        frames=[rng.integers(0,256,(h,w,3),dtype=np.uint8) for _ in range(nframe)]
        inputs=[cp.asarray(f) for f in frames];cp.cuda.Stream.null.synchronize()
        c=Chain(w,h,fn);checks=[]
        for i,inp in enumerate(inputs):
            reference=c.snapshot('original',inp)
            row={'frame':i,'edge_sha256':hashlib.sha256(reference['edge'].tobytes()).hexdigest(),'comparisons':{}}
            for mode in MODES[1:]:
                current=c.snapshot(mode,inp)
                row['comparisons'][mode]={name:int(np.count_nonzero(current[name]!=reference[name])) for name in reference}
                assert all(v==0 for v in row['comparisons'][mode].values()),(key,i,mode,row)
            checks.append(row)
        result['checks'][key]=checks;save();print('validation OK',key,nframe,'frames',flush=True)
        if not bench:continue
        for mode in MODES:
            for i in range(WARMUP):c.dispatch(mode,inputs[i%4])
            c.stream.synchronize()
            for i in range(10):c.transfer_wall(mode,frames[i%4])
        rounds=[]
        for ri in range(ROUNDS):
            order=MODES[ri%4:]+MODES[:ri%4];row={'round':ri+1,'order':order,'values':{}}
            for mode in order:
                comp=c.compute_batch(mode,inputs)
                wall=[c.transfer_wall(mode,frames[i%4]) for i in range(WALL_SAMPLES)]
                row['values'][mode]={'compute_chain_event_ms':comp,'transfer_wall_samples_ms':wall,'transfer_wall_ms':st.median(wall)}
            rounds.append(row)
            result['benchmarks'][key]={'rounds':rounds};save()
            print(key,'round',ri+1,{k:round(v['compute_chain_event_ms'],4) for k,v in row['values'].items()},flush=True)
        summary={}
        for mode in MODES:
            summary[mode]={}
            for metric in ['compute_chain_event_ms','transfer_wall_ms']:
                vals=[r['values'][mode][metric] for r in rounds]
                summary[mode][metric]={'median':st.median(vals),'min':min(vals),'max':max(vals),'round_values':vals}
        for mode in MODES:
            for metric in ['compute_chain_event_ms','transfer_wall_ms']:
                entry=summary[mode][metric];entry['speedup_vs_original']=summary['original'][metric]['median']/entry['median']
                entry['reduction_percent']=100*(1-entry['median']/summary['original'][metric]['median'])
        result['benchmarks'][key]['summary']=summary;save()
        print('SUMMARY',key,json.dumps(summary,ensure_ascii=False),flush=True)
    result['environment']['gpu_after']=gpu_state();result['all_checks_pass']=True;save()
    print('RESULT_PATH',args.out/'results.json',flush=True)

if __name__=='__main__':main()
