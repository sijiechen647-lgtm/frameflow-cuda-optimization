"""Integrated video workload, baseline and optimized kernels in one executable harness."""
import ast,hashlib,json,time,statistics,tempfile
from pathlib import Path
from collections import deque
import cv2
from abc_experiment import cp,np,CUDA_SRC,gaussian_1d
root=Path(__file__).resolve().parents[1];video=root/'data/longrun_deterministic_1080p30_1800f.mp4'; out=root/'outputs/integrated_final';out.mkdir(exist_ok=True)
extra=next(ast.literal_eval(n.value) for n in ast.parse((root/'scripts/backend_compare.py').read_text(encoding='utf8')).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXTRA' for t in n.targets)); p=cp.cuda.nvrtc.createProgram(CUDA_SRC+extra,'integrated',[],[]);cp.cuda.nvrtc.compileProgram(p,['-arch=compute_89']);m=cp.cuda.function.Module();m.load(cp.cuda.nvrtc.getPTX(p));cp.cuda.nvrtc.destroyProgram(p);fn={n:m.get_function(n) for n in ('k_bgr_to_gray','k_horizontal_shared','k_vertical_shared','k_sobel_naive','k_fused_gray_horizontal_shared','vert2','fast')}; w,h=1920,1080; weights=cp.asarray(gaussian_1d(5,1.4));cp.cuda.Stream.null.synchronize(); b=(16,16);g=((w+15)//16,(h+15)//16);wh=(np.int32(w),np.int32(h)); five=np.int32(5)
def host(shape,pin):
 return np.ndarray(shape,np.uint8,buffer=cp.cuda.alloc_pinned_memory(int(np.prod(shape)))) if pin else np.empty(shape,np.uint8)
class Slot:
 def __init__(self,opt):
  self.opt=opt;self.s=cp.cuda.Stream(non_blocking=True);self.bgr=cp.empty((h,w,3),np.uint8);self.gray,self.blur,self.edge=[cp.empty((h,w),np.uint8) for _ in range(3)];self.tmp=cp.empty((h,w),np.float32);self.inp=host((h,w,3),True) if opt else None;self.ret=host((h,w),opt)
 def submit(self,frame):
  s=self.s; inp=frame
  if self.opt: np.copyto(self.inp,frame);inp=self.inp
  cp.cuda.runtime.memcpyAsync(self.bgr.data.ptr,inp.ctypes.data,inp.nbytes,1,s.ptr)
  def k(n,gr,bl,args,sm=0):fn[n](gr,bl,args,stream=s,shared_mem=sm)
  if self.opt:
   k('k_fused_gray_horizontal_shared',((w+63)//64,(h+1)//2),(64,2),(self.bgr,self.gray,self.tmp,weights,five,*wh),544);k('vert2',(g[0],(h+31)//32),b,(self.tmp,self.blur,weights,*wh));k('fast',g,b,(self.blur,self.edge,*wh))
  else:
   k('k_bgr_to_gray',g,b,(self.bgr,self.gray,*wh));k('k_horizontal_shared',g,b,(self.gray,self.tmp,weights,five,*wh),1280);k('k_vertical_shared',g,b,(self.tmp,self.blur,weights,five,*wh),1280);k('k_sobel_naive',g,b,(self.blur,self.edge,*wh))
  cp.cuda.runtime.memcpyAsync(self.ret.ctypes.data,self.edge.data.ptr,self.ret.nbytes,2,s.ptr)
cv2.setNumThreads(1); pools=[[Slot(False)],[Slot(True),Slot(True)]];cap=cv2.VideoCapture(str(video));ok,first=cap.read();cap.release();assert ok
for pool in pools:
 for i in range(30):z=pool[i%len(pool)];z.submit(first);z.s.synchronize()
def run(opt,dest=None,check=False):
 pool=pools[opt];q=deque();hashes=[];n=0;t=time.perf_counter();c=cv2.VideoCapture(str(video));assert c.isOpened();writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),30,(w,h),False) if dest else None;assert not dest or writer.isOpened()
 def finish():
  z=q.popleft();z.s.synchronize()
  if check:hashes.append(hashlib.sha256(z.ret).hexdigest())
  if writer:writer.write(z.ret)
 while True:
  ok,frame=c.read()
  if not ok:break
  z=pool[n%len(pool)];z.submit(frame);q.append(z);n+=1
  if len(q)==len(pool):finish()
 while q:finish()
 if writer:writer.release()
 c.release();dt=time.perf_counter()-t;assert n==1800;return dict(seconds=dt,fps=n/dt,frames=n),hashes
r={'protocol':'Same CuPy/OpenCV harness, separate gray+shared H/V+naive Sobel synchronous pageable vs C64x2+vert2+fast+pinned two streams. Includes reader open, all decoding, final drain, release; encode mode includes writer open/flush. Precompiled/preallocated, 30 warmup frames outside timer. Alternating order; mp4v grayscale 30fps. Not a native CLI comparison.','gpu':str(cp.cuda.runtime.getDeviceProperties(0)['name']),'opencv':cv2.__version__,'cupy':cp.__version__,'rounds':{}};refs=run(0,check=True)[1];optrefs=run(1,check=True)[1];assert refs==optrefs;r['validation']={'compared':len(refs),'mismatches':0};print('validation OK',flush=True)
for enc in [True,False]:
 key='with_encode' if enc else 'no_encode';runs=[];r['rounds'][key]=runs
 for j in range(5):
  pair={}
  for opt in ([0,1] if j%2==0 else [1,0]):
   dest=out/('optimized.mp4' if opt else 'baseline.mp4') if enc else None;pair[['base','opt'][opt]]=run(opt,dest)[0]
  runs.append(pair); print(key,j,pair,flush=True);(out/'results.json').write_text(json.dumps(r,indent=2))
for f in ['baseline.mp4','optimized.mp4']:
 c=cv2.VideoCapture(str(out/f));n=0
 while True:
  ok,img=c.read()
  if not ok:break
  assert img.shape[:2]==(h,w);n+=1
 c.release();assert n==1800;r['validation'][f]=n
r['summary']={}
for key,rows in r['rounds'].items():
 a,b=[statistics.median(x[t]['fps'] for x in rows) for t in ['base','opt']];r['summary'][key]=dict(base_fps=a,opt_fps=b,speedup=b/a,opt_wins=sum(x['opt']['fps']>x['base']['fps'] for x in rows))
(out/'results.json').write_text(json.dumps(r,indent=2));print(r['summary'],flush=True)
