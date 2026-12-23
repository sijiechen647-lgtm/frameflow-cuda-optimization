"""Run from frameflow/scripts with the same CuPy environment as abc_experiment.py."""
from pathlib import Path
import json,time,statistics as st,argparse
parser=argparse.ArgumentParser(description='Current backend comparison. Writes a separate run directory.')
parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1]/'outputs'/'reruns'/('backend_compare_'+time.strftime('%Y%m%d_%H%M%S')))
args=parser.parse_args()
if (args.out/'results.json').exists():
 parser.error('results.json already exists; choose a new --out directory to preserve evidence')
from abc_experiment import cp,np,CUDA_SRC,gaussian_1d,Resources
EXTRA=r'''
extern "C" __global__ void vert2(const float* a,unsigned char* b,const float* k,int w,int h){
 __shared__ float t[36][16]; int i=threadIdx.x,j=threadIdx.y,x=blockIdx.x*16+i, y0=blockIdx.y*32;
 for(int r=j;r<36;r+=16)if(x<w)t[r][i]=a[reflect101(y0+r-2,h)*w+x]; __syncthreads();
 int y=y0+2*j;if(x>=w||y>=h)return; float z[6],p=0,q=0;
 #pragma unroll
 for(int n=0;n<6;n++)z[n]=t[2*j+n][i];
 #pragma unroll
 for(int n=0;n<5;n++){p+=k[n]*z[n];q+=k[n]*z[n+1];}b[y*w+x]=to_u8(p);if(y+1<h)b[(y+1)*w+x]=to_u8(q);
}
__device__ unsigned char grad(const unsigned char* a,int l,int c,int r,int u,int m,int d){int gx=a[u+r]-a[u+l]+2*(a[m+r]-a[m+l])+a[d+r]-a[d+l];int gy=a[d+l]-a[u+l]+2*(a[d+c]-a[u+c])+a[d+r]-a[u+r];return to_u8(sqrtf(float(gx*gx+gy*gy)));}
extern "C" __global__ void fast(const unsigned char* a,unsigned char* b,int w,int h){int x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y;if(x>=w||y>=h)return;int l=x-1,r=x+1,u=y-1,d=y+1;if(x==0||r==w||y==0||d==h){l=reflect101(l,w);r=reflect101(r,w);u=reflect101(u,h);d=reflect101(d,h);}b[y*w+x]=grad(a,l,x,r,u*w,y*w,d*w);}
extern "C" __global__ void fusedback(const float* a,unsigned char* b,const float* k,int w,int h){__shared__ unsigned char t[324];int i=threadIdx.x,j=threadIdx.y,x0=16*blockIdx.x,y0=16*blockIdx.y;for(int n=j*16+i;n<324;n+=256){int x=reflect101(x0+n%18-1,w),y=reflect101(y0+n/18-1,h);float p=0;
 #pragma unroll
 for(int v=0;v<5;v++)p+=k[v]*a[reflect101(y+v-2,h)*w+x];t[n]=to_u8(p);}__syncthreads();if(x0+i<w&&y0+j<h)b[(y0+j)*w+x0+i]=grad(t,i,i+1,i+2,j*18,(j+1)*18,(j+2)*18);}
'''
P=cp.cuda.nvrtc.createProgram(CUDA_SRC+EXTRA,'backend',[],[]);cp.cuda.nvrtc.compileProgram(P,['-arch=compute_89']);M=cp.cuda.function.Module();M.load(cp.cuda.nvrtc.getPTX(P));cp.cuda.nvrtc.destroyProgram(P)
K={n:M.get_function(n) for n in ('k_fused_gray_horizontal_shared','k_vertical_shared','k_sobel_naive','vert2','fast','fusedback')}; modes=['base','V','S','VS','F'];out={'checks':{},'timings':{}}; weights=gaussian_1d(5,1.4)
def dispatch(r,v,frame):
 s=r.stream; e=r.events; w,h=r.w,r.h; size=(np.int32(w),np.int32(h)); five=np.int32(5);g=r.grid;b=r.block
 t=time.perf_counter();cp.cuda.runtime.memcpyAsync(r.d_bgr.data.ptr,frame.ctypes.data,r.in_bytes,1,s.ptr)
 K['k_fused_gray_horizontal_shared'](g,b,(r.d_bgr,r.d_gray,r.d_tmp,r.weights,five,*size),shared_mem=r.shared_h,stream=s);e[0].record(s)
 if v=='F':K['fusedback'](g,b,(r.d_tmp,r.d_edges,r.weights,*size),stream=s)
 else:
  if v in ('V','VS'):K['vert2']((g[0],(h+31)//32),b,(r.d_tmp,r.d_blur,r.weights,*size),stream=s)
  else:K['k_vertical_shared'](g,b,(r.d_tmp,r.d_blur,r.weights,five,*size),shared_mem=r.shared_v,stream=s)
  e[1].record(s);K['fast' if v in ('S','VS') else 'k_sobel_naive'](g,b,(r.d_blur,r.d_edges,*size),stream=s)
 e[2].record(s);cp.cuda.runtime.memcpyAsync(r.h_edges.ctypes.data,r.d_edges.data.ptr,r.out_bytes,2,s.ptr);s.synchronize();wall=(time.perf_counter()-t)*1000;et=lambda a,b:cp.cuda.get_elapsed_time(e[a],e[b]);return [et(0,2),wall]+([] if v=='F' else [et(0,1),et(1,2)])
rng=np.random.default_rng(125);props=cp.cuda.runtime.getDeviceProperties(0);out['device']=str(props['name']);out['columns']=['backend_event_ms','wall_ms','vertical_event_ms_if_separate','sobel_event_ms_if_separate'];out['protocol']='5 rotated rounds x 16 frames per variant, 4 precreated random inputs per resolution, 20 warmups per variant; C frontend 16x16; edge output only; H2D to D2H wall; no video codecs'
for w,h in [(1,1),(1,31),(33,1),(7,9),(33,35),(641,481),(1920,1080),(3840,2160)]:
 r=Resources(w,h,weights);cp.cuda.Stream.null.synchronize();frames=[rng.integers(0,256,(h,w,3),dtype=np.uint8) for _ in range(4 if w>=1920 else 1)]; dispatch(r,'base',frames[0]); ref=r.h_edges.copy();blur=r.d_blur.get();cnt={}
 for v in modes:
  dispatch(r,v,frames[0]);cnt[v]=[int(np.count_nonzero(r.h_edges!=ref)),None if v=='F' else int(np.count_nonzero(r.d_blur.get()!=blur))];assert not any(cnt[v]),(w,h,v,cnt[v])
 out['checks'][f'{w}x{h}']=cnt
 if w<1920:continue
 runs={v:[] for v in modes}
 for v in modes:
  for i in range(20):dispatch(r,v,frames[i%4])
 for j in range(5):
  for v in modes[j:]+modes[:j]:runs[v].append([dispatch(r,v,frames[i%4]) for i in range(16)])
 med={v:np.median(np.median(a,axis=1),axis=0).tolist() for v,a in runs.items()};out['timings'][f'{w}x{h}']={'medians':med,'samples_by_round':runs};print(w,med,flush=True)
p=args.out;p.mkdir(parents=True,exist_ok=True);(p/'results.json').write_text(json.dumps(out,indent=1),encoding='utf-8')
