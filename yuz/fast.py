# fast.py - LivePortrait drawing through OpenVINO: the flow is found on every second frame and drawn in between
import lpx as L,torch,numpy as np,openvino as ov,torch.nn.functional as F,os
C=ov.Core(); H=L.H
R_={}
def comp(n,p="bf16"):  # one copy of every model for all the faces of a video
    if (n,p) not in R_: R_[(n,p)]=comp_(n,p)
    return R_[(n,p)]
def comp_(n,p):  return C.compile_model(f"{H}/{n}.xml","CPU",{"INFERENCE_PRECISION_HINT":p,"PERFORMANCE_HINT":"LATENCY","ENABLE_CPU_PINNING":False,**({"INFERENCE_NUM_THREADS":int(os.environ["OVT"])} if os.environ.get("OVT") else {})}).create_infer_request()
class Draw:
    def __init__(s,src,p="bf16",ph=None):
        s.s=src; s.g,s.w,s.h=comp("g",p),comp("w",p),comp("h",ph or p); D=s.D=L.M("warping_module").dense_motion_network; s.c=F.relu(D.norm(D.compress(src.f))); s.last={}
    def xd(s,exp,R,scale,t):
        b=exp.shape[0]; k=s.s.k; xd=scale[...,None]*(k["kp"].expand(b,-1,-1)@R+exp); xd[:,:,:2]+=t[:,None,:2]; xs=s.s.xs.expand(b,-1,-1)
        d=L.M("stitching_retargeting_module")["stitching"](torch.cat([xs.reshape(b,-1),xd.reshape(b,-1)],1)); xd=xd+d[:,:63].reshape(b,21,3); xd[...,:2]+=d[:,63:65].reshape(b,1,2); return xd
    def flow(s,xd):
        D=s.D; xs=s.s.xs; m=D.create_sparse_motions(s.c,xd,xs); q=D.create_deformed_feature(s.c,m); h=D.create_heatmap_representations(q,xd,xs)
        a=s.h.infer([torch.cat([h,q],2).reshape(1,-1,16,64,64).numpy()]); k,o=torch.from_numpy(a[0].copy()),torch.from_numpy(a[1].copy())
        return (m*k[:,:,...,None]).sum(1),o
    def mask(s,xd):
        D=s.D; xs=s.s.xs; m=D.create_sparse_motions(s.c,xd,xs); q=D.create_deformed_feature(s.c,m); h=D.create_heatmap_representations(q,xd,xs)
        a=s.h.infer([torch.cat([h,q],2).reshape(1,-1,16,64,64).numpy()]); return torch.from_numpy(a[0].copy()),torch.from_numpy(a[1].copy())
    def motion(s,xd,k): return (s.D.create_sparse_motions(s.c,xd,s.s.xs)*k[:,:,...,None]).sum(1)
    def pic(s,fl):
        d,o=fl; x=F.grid_sample(s.s.f,d,align_corners=False).reshape(1,512,64,64); x=torch.from_numpy(s.w.infer([x.numpy()])[0].copy())*o
        return (np.clip(s.g.infer([x.numpy()])[0][0].transpose(1,2,0),0,1)*255+.5).astype(np.uint8)
    def run(s,X,every=2):
        n=len(X); K=sorted(set(list(range(0,n,every))+[n-1])); fl={}
        for i in range(n):
            a=K[np.searchsorted(K,i,"right")-1]; b=K[min(len(K)-1,np.searchsorted(K,i,"right"))]
            for j in (a,b):
                if j not in fl: fl[j]=s.flow(X[j:j+1])
            [fl.pop(j) for j in list(fl) if j<a]; u=(i-a)/max(1,b-a)
            yield s.pic(tuple(p*(1-u)+q*u for p,q in zip(fl[a],fl[b])) if u else fl[a])
