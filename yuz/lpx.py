# lpx.py - LivePortrait (MIT) on the CPU, face points from MediaPipe (Apache 2.0)
import sys,os,time,subprocess; H=os.environ.get("LPDIR",os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[H+"/pk",H+"/lp"]
import numpy as np, cv2, torch, yaml, importlib.util as iu, types
torch.set_grad_enabled(False)
_L=torch.load; torch.load=lambda *a,**k:_L(*a,**{**k,"weights_only":True})
from src.utils.helper import load_model
from src.utils.camera import headpose_pred_to_degree as deg, get_rotation_matrix as rot
from src.utils.crop import crop_image
CFG=yaml.safe_load(open(H+"/lp/src/config/models.yaml"))
_m={}
def M(t):
    if t not in _m: _m[t]=load_model(f"{H}/lpw/{t}.pth",CFG,"cpu",t)
    return _m[t]
def read(f,fps=None,size=None):
    w,h=map(int,subprocess.check_output(["ffprobe","-v","error","-select_streams","v","-show_entries","stream=width,height","-of","csv=p=0",f]).decode().strip().split(",")[:2])
    vf=([f"fps={fps}"] if fps else [])
    raw=subprocess.run(["ffmpeg","-v","error","-i",f]+(["-vf",",".join(vf)] if vf else [])+["-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(-1,h,w,3)
def marks(V):
    import mediapipe as mp
    from mediapipe.tasks.python import vision as v, BaseOptions as B
    d=v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(base_options=B(model_asset_path=H+"/fl.task"),running_mode=v.RunningMode.VIDEO if len(V)>1 else v.RunningMode.IMAGE,output_face_blendshapes=True,min_face_detection_confidence=.3))
    P,S,N=[],[],None
    for i,f in enumerate(V):
        im=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(f))
        r=d.detect_for_video(im,i*40) if len(V)>1 else d.detect(im)
        if r.face_landmarks:
            P.append([[p.x*f.shape[1],p.y*f.shape[0]] for p in r.face_landmarks[0]]); S.append([c.score for c in r.face_blendshapes[0]]); N=[c.category_name for c in r.face_blendshapes[0]]
        else: P.append(None); S.append(None)
    return P,S,N
def p5(p):
    p=np.asarray(p,np.float32); return np.stack([p[[33,133,159,145]].mean(0),p[[263,362,386,374]].mean(0),p[1],p[61],p[291]]).astype(np.float32)
OV=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
def box(p,scale=2.3,vy=-.125):
    """the square LivePortrait was taught on: brows to chin, 2.3 times wider"""
    p=np.asarray(p,np.float32); top=p[[70,63,105,66,107,336,296,334,293,300],1].min(); q=p[OV]; q=q[q[:,1]>top]; x0,x1,y0,y1=q[:,0].min(),q[:,0].max(),top,q[:,1].max(); a=max(x1-x0,y1-y0)*scale; return (x0+x1)/2-a/2,(y0+y1)/2+vy*a-a/2,a
def cut(img,b,d=512):
    x,y,a=b; k=d/a; M=np.float32([[k,0,-x*k],[0,k,-y*k]]); return cv2.warpAffine(img,M,(d,d),flags=cv2.INTER_AREA if k<.8 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def ten(x): return torch.from_numpy(x.astype(np.float32)/255).permute(0,3,1,2).clamp(0,1)
def info(x):
    with torch.autocast("cpu",torch.bfloat16): k={a:b.float() for a,b in M("motion_extractor")(x).items()}
    b=k["kp"].shape[0]
    return dict(kp=k["kp"].reshape(b,-1,3),exp=k["exp"].reshape(b,-1,3),t=k["t"],scale=k["scale"],p=deg(k["pitch"])[:,None].reshape(b,1),y=deg(k["yaw"]).reshape(b,1),r=deg(k["roll"]).reshape(b,1))
def motion(f,out,fps=25):
    V=read(f,fps); P,S,N=marks(V); ok=[i for i,p in enumerate(P) if p is not None]; print(f,len(V),"kadr, yuz",len(ok))
    B=[box(P[i]) for i in ok]; b=tuple(np.median(np.array(B),0)); w=max(2,int(max(256,b[2])))  # one square for the whole clip: the head's own movement is kept
    C=np.stack([cv2.resize(cut(V[i],b,512),(256,256),interpolation=cv2.INTER_AREA) for i in ok])
    D={k:[] for k in("exp","t","scale","p","y","r","kp")}
    for i in range(0,len(C),16):
        k=info(ten(C[i:i+16])); [D[a].append(k[a].numpy()) for a in D]
    np.savez(out,ok=np.array(ok),pts=np.array([P[i] for i in ok],np.float32),bs=np.array([S[i] for i in ok],np.float32),names=np.array(N),**{a:np.concatenate(b) for a,b in D.items()})
class Src:
    def __init__(s,img,scale=2.3,vy=-.125,hint=None):
        s.img=img
        if hint is not None:  # a small face in a tall picture: look at it from nearer
            x0,y0,x1,y1=hint; a=max(x1-x0,y1-y0)*2.2; o=((x0+x1)/2-a/2,(y0+y1)/2-a/2,a); P,S,N=marks([cut(img,o)]); P=[[[u*a/512+o[0],v*a/512+o[1]] for u,v in P[0]]] if P[0] else P
        else: P,S,N=marks([img])
        s.pts=np.array(P[0],np.float32); s.bs=dict(zip(N,S[0])); s.b=box(P[0],scale,vy); s.crop=cut(img,s.b)
        x=ten(cv2.resize(s.crop,(256,256),interpolation=cv2.INTER_AREA)[None]); s.k=info(x); s.f=M("appearance_feature_extractor")(x); s.R=rot(s.k["p"],s.k["y"],s.k["r"]); s.xs=s.k["scale"][...,None]*(s.k["kp"]@s.R+s.k["exp"]); s.xs[:,:,:2]+=s.k["t"][:,None,:2]
    def draw(s,exp,R,scale,t,stitch=True):
        b=exp.shape[0]; xd=scale[...,None]*(s.k["kp"].expand(b,-1,-1)@R+exp); xd[:,:,:2]+=t[:,None,:2]; xs=s.xs.expand(b,-1,-1)
        if stitch:
            q=torch.cat([xs.reshape(b,-1),xd.reshape(b,-1)],1); d=M("stitching_retargeting_module")["stitching"](q); xd=xd+d[:,:63].reshape(b,21,3); xd[...,:2]+=d[:,63:65].reshape(b,1,2)
        o=M("warping_module")(s.f.expand(b,-1,-1,-1,-1),kp_source=xs,kp_driving=xd); return (M("spade_generator")(feature=o["out"]).permute(0,2,3,1).clamp(0,1).numpy()*255).astype(np.uint8)
def T(x): return torch.from_numpy(np.asarray(x,np.float32))
def write(f,F,fps=25,au=None):
    h,w=F[0].shape[:2]; p=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r",str(fps),"-i","-"]+(["-i",au,"-shortest"] if au else [])+["-c:v","libx264","-crf","18","-pix_fmt","yuv420p",f],stdin=subprocess.PIPE); [p.stdin.write(np.ascontiguousarray(x).tobytes()) for x in F]; p.stdin.close(); p.wait()
