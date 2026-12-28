"""Frozen 64-D pre-call feature contract; no future or IDM input."""
import numpy as np

def normmean(a):return float(np.linalg.norm(a,axis=1).mean()) if len(a) else 0.
def rough(a):return normmean(np.diff(a,axis=0)) if len(a)>1 else 0.
def extract(state,score,steps,limit,count,last,i,previous,obs,fast,history):
    state=np.asarray(state,float);fast=np.asarray(fast,float)
    assert state.shape==(24,) and fast.shape==(32,7)
    x=list(state)+[float(score),steps/limit,count/4,1. if last is None else min(4,i-last)/4,
                   0. if previous is None else float(previous),float(previous is not None)]
    h=history[-3:];eef=np.asarray(obs['robot0_eef_pos'],float);grip=np.asarray(obs['robot0_gripper_qpos'],float)
    assert eef.shape==(3,) and grip.shape==(2,)
    if h:
        positions=np.stack([r['eef'] for r in h]+[eef]);path=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
        displacement=float(np.linalg.norm(eef-h[0]['eef']));lastact=np.asarray(h[-1]['actions'],float)
        allact=np.concatenate([r['actions'] for r in h])[:,:3]
        valid=(np.linalg.norm(allact[:-1],axis=1)>1e-8)&(np.linalg.norm(allact[1:],axis=1)>1e-8)
        reversal=float((np.sum(allact[:-1]*allact[1:],axis=1)[valid]<0).mean()) if valid.any() else 0.
        x += [float(np.linalg.norm(eef-h[-1]['eef'])),displacement,path,displacement/max(path,1e-8),
              float(np.linalg.norm(grip-h[-1]['grip'])),float(np.linalg.norm(grip-h[0]['grip'])),
              normmean(lastact[:,:3]),float(np.linalg.norm(lastact[:,:3].sum(axis=0))),reversal,
              rough(lastact[:,:3]),rough(lastact[:,3:6]),len(h)/3]
        u=fast[0,:3];v=lastact[-1,:3];denom=float(np.linalg.norm(u)*np.linalg.norm(v))
        cosine=float(np.dot(u,v)/denom) if np.linalg.norm(u)>1e-8 and np.linalg.norm(v)>1e-8 else 0.
    else:x += [0.]*12;cosine=0.
    a=fast[:10];t=a[:,:3];rot=a[:,3:6];g=a[:,6]
    x += [normmean(t),float(np.linalg.norm(t,axis=1).max()),float(np.linalg.norm(t.sum(axis=0))),rough(t),
          normmean(rot),rough(rot),float(g.mean()),float(g.max()-g.min()),float(np.sum(g[:-1]*g[1:]<0)/9),cosine]
    for key in ['agentview_image','robot0_eye_in_hand_image']:
        raw=np.asarray(obs[key]);assert raw.dtype==np.uint8 and raw.ndim==3 and raw.shape[-1]==3
        gray=raw.astype(np.float64)@np.array([.299,.587,.114])/255
        lap=gray[2:,1:-1]+gray[:-2,1:-1]+gray[1:-1,2:]+gray[1:-1,:-2]-4*gray[1:-1,1:-1]
        x += [float(gray.mean()),float(gray.std()),float(np.abs(np.diff(gray,axis=1)).mean()),
              float(np.abs(np.diff(gray,axis=0)).mean()),float(((gray<=.02)|(gray>=.98)).mean()),float(lap.var())]
    value=np.asarray(x,np.float64);assert value.shape==(64,) and np.isfinite(value).all()
    return value

def fit(X,y,w,dimension):
    X=np.asarray(X,float)[:,:dimension];y=np.asarray(y,float);w=np.asarray(w,float);w=w*len(w)/w.sum()
    mean=np.average(X,axis=0,weights=w);var=np.average((X-mean)**2,axis=0,weights=w);scale=np.sqrt(var);constant=scale==0;scale[constant]=1
    z=(X-mean)/scale;z[:,constant]=0;Z=np.column_stack([np.ones(len(X)),z]);penalty=np.diag([0.]+[10.]*dimension)
    beta=np.linalg.solve(Z.T@(w[:,None]*Z)+penalty,Z.T@(w*y))
    return dict(mean=mean.tolist(),scale=scale.tolist(),constant=constant.tolist(),beta=beta.tolist(),dimension=dimension,alpha=10.,threshold=0.)

def predict(model,X):
    X=np.asarray(X,float)[...,:model['dimension']];z=(X-np.asarray(model['mean']))/np.asarray(model['scale'])
    z[...,np.asarray(model['constant'],bool)]=0
    return np.asarray(model['beta'])[0]+z@np.asarray(model['beta'])[1:]

def selftest():
    obs={'robot0_eef_pos':np.zeros(3),'robot0_gripper_qpos':np.zeros(2),
         'agentview_image':np.full((8,8,3),127,np.uint8),'robot0_eye_in_hand_image':np.full((8,8,3),127,np.uint8)}
    fast=np.zeros((32,7));fast[:10,0]=np.arange(10)
    x=extract(np.zeros(24),.2,0,400,0,None,0,None,obs,fast,[])
    assert x.shape==(64,) and np.all(x[30:42]==0) and x[42]==4.5 and x[43]==9 and x[44]==45 and x[45]==1
    assert x[57]==0 and x[63]==0
    X=np.stack([x,x+1,x+2,x+3]);m=fit(X,[-1,-1,1,1],np.ones(4),64)
    assert predict(m,X)[-1]>predict(m,X)[0]
    assert predict(m,np.array([X[0],X[3]])).shape==(2,)
    return dict(status='PASS',feature_dimension=64,known_action_statistics=True,training_sign=True)
