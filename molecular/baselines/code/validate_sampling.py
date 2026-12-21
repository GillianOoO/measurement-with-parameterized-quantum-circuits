"""Validate the two MPS sampling branches against direct tensor rotations of dense states."""
from common import *
from pauli_large import samples, get_mps, system

def dense_reference(state,setting,seed,size):
    H=np.array([[1,1],[1,-1]])/np.sqrt(2.)
    U={1:H,2:H@np.diag([1.,-1j])}
    n=len(setting)
    psi=state.reshape((2,)*n)
    for j,letter in enumerate(setting):
        if letter!=3:
            psi=np.moveaxis(np.tensordot(U[letter],psi,axes=(1,j)),0,j)
    prob=np.abs(psi.ravel())**2
    assert abs(prob.sum()-1.)<1.e-12
    rng=np.random.default_rng(seed)
    if size>=1000:
        cdf=np.cumsum(prob/prob.sum())
        cdf[-1]=1.
        outcomes=np.searchsorted(cdf,rng.random(size),side='right')
    else:
        # Each prefix is assigned mass by summing all its continuations.
        u=rng.random((size,n))
        outcomes=np.zeros(size,dtype=int)
        for j in range(n):
            mass=prob.reshape(2**j,2,-1).sum(axis=-1)
            p=mass[outcomes,0]/mass[outcomes].sum(axis=1)
            outcomes=2*outcomes+(u[:,j]>=p)
    return (outcomes[:,None]>>np.arange(n-1,-1,-1))&1

def run():
    checks=[]
    for mol in ['BeH2','N2']:
        mps=get_mps(mol)
        case=system(mol)
        root=OUT/'pauli'/mol
        seeds=read(root/'seeds.csv')
        for method in ['OGM','SG','Derand']:
            m=[r for r in seeds if r['method']==method]
            selection=[max(m,key=lambda r:int(r['n'])),max(m,key=lambda r:r['setting'].count('2'))]
            for j,r in enumerate(selection):
                size=1000 if not j else 50
                seed=int(r['seed'])
                setting=tuple(map(int,r['setting']))
                x=samples(mps,setting,seed,size)
                y=dense_reference(case['state'],setting,seed,size)
                differences=int(np.count_nonzero(x!=y))
                checks.append(dict(molecule=mol,method=method,setting=r['setting'],seed=seed,
                    samples=size,bit_count=x.size,bit_mismatches=differences))
                assert differences==0,checks[-1]
    write(OUT/'sampler_audit.csv',checks)
    print('matched dense reference:',sum(r['bit_count'] for r in checks),'bits in',len(checks),'tests')
if __name__=='__main__':run()
