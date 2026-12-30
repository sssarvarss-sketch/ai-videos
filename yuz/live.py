# live.py - real faces for the presenters: the look, brows, blinks and head of a real speaker (Mixkit free videos), lips from the speech
import os,sys; sys.path[:0]=[os.environ.get("LPDIR",os.path.dirname(os.path.abspath(__file__)))+"/pk"]
import numpy as np,cv2,torch
import fast as Q,lpx as L,pose as K
H=L.H
DRV={"o":("m28287.npz",.50,0),"k":("m28287.npz",.40,95),"a":("m28287.npz",.45,190),"z":("m28287.npz",.40,260)}
TUNE={"o":dict(rest=-.45,sm=.40,op=74),"k":dict(rest=-.42,sm=.35,op=68),"a":dict(rest=-.45,sm=.30,op=70),"z":dict(rest=-.45,sm=.30,op=70)}
BR={"k":.6,"z":.6,"a":.8}  # quiet brows: no pained look
for _i,_h in enumerate("mnglsrjt"):  # presenters of the firms: the women move like Kumush, the men like Otabek, each from another moment
    _w=_h in "mngl"; DRV[_h]=("m28287.npz",.40 if _w else .46,40+57*_i); TUNE[_h]=dict(TUNE["k" if _w else "o"]); BR[_h]=.6 if _w else .8
MK=18; DIS=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); GX,GY=np.meshgrid(np.arange(512,dtype=np.float32),np.arange(512,dtype=np.float32))
def soft(A,s):
    n=int(s*3)+1; g=np.exp(-.5*(np.arange(-n,n+1)/s)**2); g/=g.sum(); B=A.reshape(len(A),-1); return np.stack([np.convolve(np.pad(B[:,i],n,mode="edge"),g,"valid") for i in range(B.shape[1])],1).reshape(A.shape)
def swing(D,n,fps,off):
    """a real person's performance played to and fro, without a jump"""
    m=len(D["exp"]); k=(np.arange(n)*25/fps+off)%(2*m-2); k=np.where(k>m-1,2*m-2-k,k); a=np.floor(k).astype(int); b=np.minimum(a+1,m-1); u=(k-a)
    def g(x,s): x=soft(np.asarray(x,np.float64).reshape(m,-1),s); return (x[a]*(1-u)[:,None]+x[b]*u[:,None])
    return g(D["exp"]-np.median(D["exp"],0),.8).reshape(n,21,3),*[g(D[q]-np.median(D[q]),1.6)[:,0] for q in "pyr"]
class Face:
    """one presenter: the still picture, then every frame of the video"""
    def __init__(s,clip,h):
        s.c=clip; s.h=h; a=clip.v[0]; w=clip.w; rgb=a[:,:w].astype(np.float32); al=np.clip((a[:,w:,0].astype(np.float32)-12)/231,0,1)
        hard=(cv2.erode(al,np.ones((5,5)))>.98).astype(np.float32); fill=rgb*hard[...,None]; ww=hard.copy(); acc=fill.copy(); wa=ww.copy()
        for q in (3,9,27,81): f,g=cv2.GaussianBlur(fill,(0,0),q),cv2.GaussianBlur(ww,(0,0),q); k=(wa<.05); acc[k]=(f/np.maximum(g,1e-5)[...,None])[k]; wa[k&(g>1e-3)]=1  # hair goes on behind the edge, so no light rim
        s.rgb=np.clip(rgb*al[...,None]*0+np.where(hard[...,None]>0,rgb,acc),0,255).astype(np.uint8); s.src=L.Src(s.rgb,hint=clip.meta.get("fc")); print("live",clip.name,"smile",round(s.src.bs["mouthSmileLeft"],2),"jaw",round(s.src.bs["jawOpen"],2),flush=True); s.al=L.cut((al*255).astype(np.uint8),s.src.b).astype(np.float32)/255; s.d=Q.Draw(s.src); s.fl={}
        e=np.minimum(np.arange(512),np.arange(512)[::-1])/46.; e=np.clip(e,0,1); s.m=(np.minimum.outer(e,e)); s.m=s.m*s.m*(3-2*s.m)
        T=lambda q:np.array([[q[0],-q[1],q[2]],[q[1],q[0],q[3]],[0,0,1]],np.float64); s.T0=np.linalg.inv(T(clip.tr[0])); s.T=T
        x,y,b=s.src.b; s.B=np.array([[b/512,0,x],[0,b/512,y],[0,0,1]])
    def plan(s,R,M,talk,fps):
        """R opening and rounding, M the mood, talk 1 where this person speaks"""
        n=len(R); f,g,off=DRV[s.h]; E,p,y,r=swing(np.load(H+"/"+f),n,fps,off); E[:,1:3]*=BR.get(s.h,1); T_=TUNE[s.h]; k=s.src.k; on=soft(talk.astype(float)[:,None],4)[:,0]
        d=torch.zeros(n,21,3); live=.45+.45*on; ids=[1,2,11,13,15,16,18]; d[:,ids]+=L.T((E*live[:,None,None])[:,ids])
        o=R[:,1]*R[:,0]*talk; rr=R[:,2]*R[:,0]*talk; sm=T_["rest"]+T_["sm"]*np.clip(M[:,1],-1,1.25)*(1-.25*on)
        K.smile(d,sm); K.aaa(d,T_["op"]*o-20*np.clip(1-o/.16,0,1)); K.woo(d,14*np.clip(-rr,0,1)); K.eee(d,9*np.clip(rr+.25*np.clip(o,0,.4),0,1)*np.clip(o/.2,0,1)); K.brow(d,7*M[:,0]-9*M[:,5]+4*M[:,4])
        hp=lambda a:L.T(a)[:,None]; w=.55+.45*on
        P=k["p"]+hp(g*w*p+2.4*M[:,2]); Y=k["y"]+hp(g*w*y+2.4*M[:,3]); Z=k["r"]+hp(g*w*r+1.9*M[:,7]); s.X=s.d.xd(k["exp"]+d,L.rot(P,Y,Z),k["scale"].expand(n,-1),k["t"].expand(n,-1)); s.n=n; s.fl={}; s.mk={}; s.mv={}; s.K=None
    def mask(s,j):
        """which part of the face follows which point: it changes slowly, so it is asked every MK frames"""
        if j not in s.mk:
            for q in [q for q in s.mk if abs(q-j)>2*MK]: s.mk.pop(q)
            s.mk[j]=s.d.mask(s.X[j:j+1])
        return s.mk[j]
    def flow(s,i):
        a=i-i%MK; b=min(a+MK,s.n-1); k,o=s.mask(a)
        if i!=a and b>a: k2,o2=s.mask(b); u=(i-a)/(b-a); k,o=k*(1-u)+k2*u,o*(1-u)+o2*u
        return s.d.motion(s.X[i:i+1],k),o
    def keys(s):
        """as many key frames as the face really needs: every second one in quick speech and blinks, up to every sixth when it is still"""
        X=s.X.numpy(); K=[0]
        while K[-1]<s.n-1:
            a=K[-1]
            for g in (6,5,4,3,2):
                b=min(a+g,s.n-1)
                if g==2 or b<=a+1: break
                u=((np.arange(a+1,b)-a)/(b-a))[:,None,None]
                if np.abs(X[a+1:b]-(X[a]*(1-u)+X[b]*u)).max()<.0045: break
            K.append(b)
        return np.array(K)
    def pair(s,i):
        if s.K is None: s.K=s.keys(); print("kalit",s.h,len(s.K),"/",s.n,flush=True)
        j=int(np.searchsorted(s.K,i,"right"))-1; return int(s.K[j]),int(s.K[min(j+1,len(s.K)-1)])
    def shot(s,i):
        """the drawn picture of frame i with its edge"""
        if i not in s.fl:
            for j in [j for j in s.fl if abs(j-i)>8]: s.fl.pop(j)
            fl=s.flow(i); pic=s.d.pic(fl); m=fl[0][0,5:11,:,:,:2].mean(0).numpy(); m=cv2.resize(m,(512,512),interpolation=cv2.INTER_CUBIC); al=cv2.remap(s.al,((m[...,0]+1)*256-.5).astype(np.float32),((m[...,1]+1)*256-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            q=pic.astype(np.float32); s.fl[i]=(q+.55*(q-cv2.GaussianBlur(q,(0,0),1.3)),al,cv2.resize(cv2.cvtColor(pic,cv2.COLOR_RGB2GRAY),(256,256),interpolation=cv2.INTER_AREA))
        return s.fl[i]
    def face(s,i):
        """the key frames are drawn, those between are moved along the picture itself"""
        i=min(i,s.n-1); a,b=s.pair(i)
        if i==a or b<=a: return s.shot(a)[:2]
        A,B=s.shot(a),s.shot(b); u=(i-a)/(b-a)
        if (a,b) not in s.mv: s.mv={(a,b):cv2.resize(DIS.calc(A[2],B[2],None),(512,512))*2}
        v=s.mv[(a,b)]; w=lambda x,k:cv2.remap(x,(GX+v[...,0]*k).astype(np.float32),(GY+v[...,1]*k).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        return w(A[0],-u)*(1-u)+w(B[0],1-u)*u,w(A[1],-u)*(1-u)+w(B[1],1-u)*u
    def talk(s,i,f):
        """body frame i with the face of video frame f: colour and mask"""
        c=s.c; a=c.v[i]; h,w=a.shape[0],c.w; rgb=a[:,:w].astype(np.float32); al=np.clip((a[:,w:,0].astype(np.float32)-12)/231,0,1); q,fa=s.face(f)
        A=(s.T(c.tr[i])@s.T0@s.B)[:2]; W=lambda x,b=0:cv2.warpAffine(x,A,(w,h),flags=cv2.INTER_CUBIC if b else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        m=W(s.m.astype(np.float32)); C=np.clip(W(q,1),0,255); F=np.clip(W(fa),0,1); rgb=rgb*(1-m[...,None])+C*m[...,None]; al=al*(1-m)+F*m; return rgb,al
def mapped(f,k):
    """array k of an .npz read from the disk only when needed: two videos at a time share the memory"""
    import zipfile
    i=zipfile.ZipFile(f).getinfo(k+".npy")
    if i.compress_type: return np.load(f)[k]
    with open(f,"rb") as h:
        h.seek(i.header_offset+26); p=int.from_bytes(h.read(2),"little")+int.from_bytes(h.read(2),"little"); h.seek(p,1); ver=np.lib.format.read_magic(h); sh,fo,dt=(np.lib.format.read_array_header_1_0 if ver[0]==1 else np.lib.format.read_array_header_2_0)(h)
        return np.memmap(f,dt,"r",h.tell(),sh,"F" if fo else "C")
class Body:
    """a whole moving body (arms, hands, cloth), made beforehand; gc/<h>_<n>.npz"""
    def __init__(s,f,h,sharp):
        D=np.load(f); s.v,s.a=mapped(f,"v"),mapped(f,"a"); s.n,s.h,s.w=s.v.shape[:3]; s.fps=25; s.loop=2; s.name=os.path.basename(f)[:-4]; s.D={k:L.T(D[k]) for k in("p","y","r","t","scale")}; s.face=sharp; s.who=h; s.src=sharp.src; s.d=sharp.d; s.fl={}; s.ix=None
        s.box=D["box"]; P=D["pts"]; s.M=[]; yy=P[:,10,1]; s.top=float(np.median(yy)); s.eye=float(np.median(P[:,[33,263],1])); s.low=None
        for i in range(s.n):
            x,y,a=s.box[i]; q=((P[i][L.OV]-[x,y])*512/a); m=np.zeros((512,512),np.float32); c=q.mean(0); q=c+(q-c)*np.array([.97,1.0]); q[:,1]+=np.where(q[:,1]>c[1],8,6); cv2.fillConvexPoly(m,cv2.convexHull(q.astype(np.float32)).astype(np.int32),1.0); s.M.append((cv2.GaussianBlur(m,(0,0),9)*255).astype(np.uint8))
    def at(s,t,L_=None):
        k=int(max(0,t)*s.fps)%(2*s.n-2); return k if k<s.n else 2*s.n-2-k
    def plan(s,R,M,talk,fps):
        n=len(R); f,g,off=DRV[s.who]; E,p,y,r=swing(np.load(H+"/"+f),n,fps,off); E[:,1:3]*=BR.get(s.who,1); T_=TUNE[s.who]; on=soft(talk.astype(float)[:,None],4)[:,0]; d=torch.zeros(n,21,3); ids=[1,2,11,13,15,16,18]; E[:,[13,16]]*=.4; d[:,ids]+=L.T((E*(.45+.45*on)[:,None,None])[:,ids])
        o=R[:,1]*R[:,0]*talk; rr=R[:,2]*R[:,0]*talk; sm=T_["rest"]+T_["sm"]*np.clip(M[:,1],-1,1.25)*(1-.25*on)
        K.smile(d,sm); K.aaa(d,T_["op"]*o-20*np.clip(1-o/.16,0,1)); K.woo(d,14*np.clip(-rr,0,1)); K.eee(d,9*np.clip(rr+.25*np.clip(o,0,.4),0,1)*np.clip(o/.2,0,1)); K.brow(d,7*M[:,0]-9*M[:,5]+4*M[:,4])
        s.e=s.src.k["exp"]+d; s.mv=(L.T(1.6*M[:,2]),L.T(1.2*M[:,3])); s.N=n; s.fl={}
    def flow(s,f):
        f=min(max(f,0),s.N-1)
        if f not in s.fl:
            for j in [j for j in s.fl if abs(j-f)>4]: s.fl.pop(j)
            i=s.ix(f); D=s.D; R=L.rot(D["p"][i:i+1]+s.mv[0][f:f+1,None]*.6,D["y"][i:i+1]+s.mv[1][f:f+1,None]*.6,D["r"][i:i+1]); x=D["scale"][i:i+1][...,None]*(s.src.k["kp"]@R+s.e[f:f+1]); x[:,:,:2]+=D["t"][i:i+1][:,None,:2]; s.fl[f]=s.d.flow(x)
        return s.fl[f]
    def talk(s,f,ix):
        """video frame f; ix: video frame -> body frame"""
        if s.ix is None or any(s.ix(q)!=ix(q) for q in(f,f+1)): s.fl={}
        s.ix=ix; i=ix(f); a=f-f%2; fl=s.flow(a)
        if f!=a: g=s.flow(a+2); fl=tuple((p+q)/2 for p,q in zip(fl,g))
        q=s.d.pic(fl).astype(np.float32); q=q+.45*(q-cv2.GaussianBlur(q,(0,0),1.3)); v=s.v[i]; x,y,b=s.box[i]; t=L.cut(v,(x,y,b)).astype(np.float32); m=s.M[i].astype(np.float32)/255
        lo=lambda z:cv2.resize(cv2.GaussianBlur(cv2.resize(z*m[...,None],(64,64),interpolation=cv2.INTER_AREA),(0,0),7)/np.maximum(cv2.GaussianBlur(cv2.resize(m,(64,64),interpolation=cv2.INTER_AREA),(0,0),7),.05)[...,None],(512,512)); q=q+.75*(lo(t)-lo(q))
        x0,y0=int(max(0,x)),int(max(0,y)); x1,y1=int(min(s.w,x+b)),int(min(s.h,y+b)); k=b/512; A=np.float32([[k,0,x-x0],[0,k,y-y0]]); sz=(x1-x0,y1-y0); F=cv2.warpAffine(q,A,sz,flags=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC); W=cv2.warpAffine(m,A,sz)[...,None]
        out=v.astype(np.float32); out[y0:y1,x0:x1]=out[y0:y1,x0:x1]*(1-W)+np.clip(F,0,255)*W; return out,s.a[i].astype(np.float32)/255
