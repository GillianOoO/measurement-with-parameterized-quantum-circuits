"""Pauli Audit. Extracted from run_pauli_loggrid.py."""

from __future__ import annotations


import hashlib
import math
import numpy as np

TS=(500,965,1864,3598,6947,13413,25897,50000)

def seed_for(molecule,method,T):
 return int.from_bytes(hashlib.sha256(f'20261207-loggrid|{molecule}|{method}|{T}'.encode()).digest()[:4],'little')

class IndependentBornAudit:
 """Direct tensor-product measurement, independent of joint-pattern caching."""
 def __init__(self,obs,w,state,offset):
  self.obs,self.w,self.state,self.offset=obs,w,state,offset
  self.n=obs.shape[1];D=len(state)
  bits=(np.arange(D)[:,None]>>(np.arange(self.n-1,-1,-1)))&1
  self.signs=1-2*((bits@(obs!=0).T)%2)
  self.cache={}
  h=np.array([[1,1],[1,-1]],complex)/math.sqrt(2)
  self.rot={1:h,2:h@np.diag([1,-1j]),3:np.eye(2)}
 def probability(self,basis):
  key=tuple(map(int,basis))
  if key not in self.cache:
   v=self.state.reshape((2,)*self.n)
   for site,code in enumerate(key):
    if code!=3:
     v=np.tensordot(self.rot[code],v,axes=(1,site));v=np.moveaxis(v,0,site)
   p=np.abs(v.reshape(-1))**2
   assert abs(float(p.sum())-1)<1e-12
   self.cache[key]=p/p.sum()
  return self.cache[key]
 def moments(self,schedule):
  bases,counts=np.unique(schedule,axis=0,return_counts=True)
  hits=np.all((self.obs[:,None,:]==0)|(self.obs[:,None,:]==bases[None,:,:]),axis=2)
  nhit=hits@counts
  mean=float(self.offset);variance=0.0
  for j,(basis,count) in enumerate(zip(bases,counts)):
   active=np.flatnonzero(hits[:,j]);p=self.probability(basis)
   score=self.signs[:,active]@(self.w[active]/nhit[active])
   mu=float(p@score);mean+=int(count)*mu
   variance+=int(count)*float(p@(score-mu)**2)
  return mean,variance,nhit,bases,counts
