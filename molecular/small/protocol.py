"""Polynomial F³–R2 redistribution, one-body completion and calibrated selection."""
import numpy as np
import math
from scipy.optimize import minimize
from .algebra import Action,params,leaf_params,certified
from .shallow_collector_redistribution import (
    collector_dictionary, collector_matrix, symmetric_vector, dictionary_diagnostics,
    equality_project, greedy_exact_fill, collector_tailored_extra_shallow_rotations)
CAL_T=(100,200,300,500,800,1200,2000,3000)
TAU=1.e-10



def proxy(h,rotations,Z,directions,Q):
    m=len(h)
    n=len(rotations)
    pair=(1<<2)-1
    hf=Action(m,[[(pair|(pair<<m),1.)]])
    v0=hf.action(params(h,np.zeros((m,)*4))[None])[1:,0]
    v=hf.action(leaf_params(rotations,Z,np.zeros_like(directions)))[1:]
    q=hf.action(leaf_params(rotations,np.zeros_like(Z),directions))[1:]
    # Center by dropping the input determinant. For each leaf the sole free
    # scalar is a weighted least-squares coefficient along q[:,i]. Eliminate
    # the orthogonal complement before solving the joint collector system.
    norm=np.linalg.norm(q,axis=0)
    dots=np.sum(q*v,axis=0)
    proj=np.divide(dots,norm,out=np.zeros_like(dots),where=norm!=0)
    xi=np.zeros(n)
    for _ in range(6):
        variance=np.r_[np.linalg.norm(v0+q@xi)**2,np.sum((v-q*xi)**2,axis=0)]
        p=np.sqrt(np.maximum(variance,1e-16))
        w=np.sqrt(p/p.sum())
        A=np.vstack((q/w[0],np.diag(norm/w[1:])))
        y=np.r_[-v0/w[0],proj/w[1:]]
        xi=np.linalg.lstsq(A,y,rcond=None)[0]
    return xi


def redistribute(h,R,Z):
    dirs=Z.sum(axis=2)-.5*np.diagonal(Z,axis1=1,axis2=2)
    if not len(R):
        return h.copy(),dirs,dict(name='empty',xi=[],costs=[])
    Q=np.einsum('tik,tk,tjk->tij',R,dirs,R)
    start=proxy(h,R,Z,dirs,Q)
    def collector(x):
        C=h+np.einsum('t,tij->ij',x,Q)
        return .5*(C+C.T)
    def objective(x):
        B=np.sum(np.abs(np.linalg.eigvalsh(collector(x))))
        return float(B+sum(certified(z,-t*d) for z,d,t in zip(Z,dirs,x)))
    result=minimize(objective,start,method='Powell',
                    options={'maxiter':3,'maxfev':8,'xtol':2.e-3,'ftol':2.e-5})
    choices=[np.zeros(len(R)),start,result.x]
    costs=[objective(x) for x in choices]
    best=np.argmin(costs)
    xi=choices[best]
    return collector(xi),-xi[:,None]*dirs,dict(name=['zero','hf','Powell'][best],
            xi=xi,proxy_xi=start,costs=costs,evaluations=result.nfev)


def cover(case,C,R,depth):
    trials=[]
    b=symmetric_vector(C)
    factor=max(1.,np.linalg.norm(b))
    assert np.isclose(factor,max(1.,np.linalg.norm(C)))
    k=len(R)
    for d in ((depth,) if k else (1,2,3)):
        if d==1:
            # With one layer on (0,1),(2,3) followed by (1,2), each
            # column misses site 0 or 3. The 03 entry forces rank < 10.
            trials.append(dict(depth=1,upper_rank=9,status='structural impossibility'))
            continue
        for L in range(1,9):
            extra,greedy,layout=collector_tailored_extra_shallow_rotations(
                R,C,d,L,f'{case}|K{k}|dR{d}',400)
            bank=np.concatenate([R,extra])
            A=collector_dictionary(bank)
            rank,condition,singular,_=dictionary_diagnostics(A,TAU)
            best=np.linalg.lstsq(A,b,rcond=TAU)[0]
            least=np.linalg.norm(A@best-b)/factor
            trials.append(dict(depth=d,L=L,rank=rank,relative_ls=least))
            if rank!=10 or least>TAU:
                continue
            x,_=greedy_exact_fill(A,b,4*k,greedy,TAU)
            x=equality_project(x,A,b,TAU)
            if np.linalg.norm(A@x-b)>TAU*factor:
                continue
            eta=x.reshape(-1,4)
            error=np.linalg.norm(collector_matrix(bank,eta)-C)/factor
            if error<=5*TAU:
                return d,bank,eta,dict(trials=trials,L=L,condition=condition,
                    error=error,singular=singular,extra_angles=layout['selected_flat_angles'])
    raise RuntimeError(f'{case}, K={k}, no feasible cover: {trials}')


def allocate(T,lam):
    assert T>=len(lam)
    q=(T-len(lam))*lam/lam.sum()
    floors=np.floor(q).astype(int)
    counts=floors+1
    order=np.argsort(-(q-floors),kind='stable')
    counts[order[:T-counts.sum()]]+=1
    assert counts.sum()==T and np.all(counts>=1)
    return counts,float(np.sum(lam**2/counts))


def calibrate(candidates,train):
    approx=[]; sample=[]
    for c in candidates[1:]:
        if c['xa']>0:
            approx.append(np.mean((c['bias'][train]/c['xa'])**2))
        for T in CAL_T:
            counts,q=allocate(T,c['scale'])
            s=np.mean(np.sum(c['var'][:,train]/counts[:,None],axis=0))
            sample.append((q,s/q))
    threshold=max(1.e-30,1.e-12*np.median([x[0] for x in sample]))
    ws=[x[1] for x in sample if x[0]>threshold]
    assert len(approx)==10 and len(ws)==80
    return dict(wa=math.sqrt(np.mean(approx)),ws=math.sqrt(np.mean(ws)),
                ratios_a=approx,ratios_s=ws,threshold=threshold)


def select(T,bank,w):
    points=[]
    for c in bank:
        if T<len(c["scale"]):
            continue
        n,q=allocate(T,c['scale'])
        points.append(dict(shots=T,Kdd=c['Kdd'],xa=c['xa'],xs=math.sqrt(q),
            loss=math.hypot(w['wa']*c['xa'],w['ws']*math.sqrt(q)),counts=n))
    if not points:
        raise ValueError(f"No feasible measurement allocation at T={T}")
    chosen=min(points,key=lambda p:(p['loss'],p['Kdd']))
    return chosen,points
