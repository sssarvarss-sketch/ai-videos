import torch
def knobs(b=1): return torch.zeros(b,21,3)
def smile(d,v): 
    v=torch.as_tensor(v,dtype=torch.float32)
    for i,c,k in((20,1,-.01),(14,1,-.02),(17,1,.0065),(17,2,.003),(13,1,-.00275),(16,1,-.00275),(3,1,-.0035),(7,1,-.0035)): d[:,i,c]+=v*k
def aaa(d,v):
    v=torch.as_tensor(v,dtype=torch.float32)
    for i,c,k in((19,1,.001),(19,2,.0001),(17,1,-.0001)): d[:,i,c]+=v*k
def eee(d,v):
    v=torch.as_tensor(v,dtype=torch.float32)
    for i,c,k in((20,2,-.001),(20,1,-.001),(14,1,-.001)): d[:,i,c]+=v*k
def woo(d,v):
    v=torch.as_tensor(v,dtype=torch.float32)
    for i,c,k in((14,1,.001),(3,1,-.0005),(7,1,-.0005),(17,2,-.0005)): d[:,i,c]+=v*k
def brow(d,v):
    v=torch.as_tensor(v,dtype=torch.float32)
    d[:,1,1]+=v*.001; d[:,2,1]-=v*.001
