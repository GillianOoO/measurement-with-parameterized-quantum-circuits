"""Fc Sampling. Extracted from replay_fig3_fc_empirical50.py."""

from __future__ import annotations
import noise_grid as base
import fc_grouping
import fc_circuit
import fc_noise

def dependencies():
    return fc_circuit,fc_grouping,fc_noise

import numpy as np
from numba import njit
from qiskit import transpile
from qiskit.quantum_info import Clifford, Pauli

def compiled_group(depth,noise,group):
    complete=depth.complete_commuting_basis([term.label for term in group])
    expanded=depth.build_expanded_yen_circuit(complete)
    core=Clifford(expanded)
    local=depth.local_qwc_diagonalizer(core,complete)
    expanded.compose(local,inplace=True)
    final=Clifford(expanded)
    raw=core.to_circuit()
    raw.compose(local,inplace=True)
    optimized=transpile(raw,basis_gates=list(depth.BASIS_GATES),
        optimization_level=1,seed_transpiler=depth.DEFAULT_SEED)
    if Clifford(optimized)!=final:
        raise RuntimeError("FC compilation changed the unitary")
    masks=[];signs=[]
    for term in group:
        transformed=Pauli(term.label).evolve(final,frame="s")
        if np.any(transformed.x):
            raise RuntimeError("FC observable is not diagonal after rotation")
        masks.append(noise.qiskit_mask(transformed,"z"))
        signs.append(noise.pauli_sign(transformed))
    return optimized,np.array(masks,np.uint64),np.array(signs)

def flip_maps(noise,circuit):
    operations=noise.compiled_operations(circuit)
    x=np.zeros(circuit.num_qubits,np.uint64)
    z=np.array([1<<q for q in range(circuit.num_qubits)],np.uint64)
    maps=[]
    for name,qubits,params in reversed(operations):
        if name=="cx":
            control,target=qubits
            table=[]
            for code in range(16):
                xf=((code&1)<<control)|(((code>>1)&1)<<target)
                zf=(((code>>2)&1)<<control)|(((code>>3)&1)<<target)
                mask=0
                for output in range(circuit.num_qubits):
                    if ((xf&int(z[output]))^(zf&int(x[output]))).bit_count()&1:
                        mask|=1<<output
                table.append(mask)
            maps.append(table)
            x^=((x>>np.uint64(control))&np.uint64(1))<<np.uint64(target)
            z^=((z>>np.uint64(target))&np.uint64(1))<<np.uint64(control)
        elif name=="rz":
            turns=int(round(params[0]/(np.pi/2)))
            assert abs(params[0]-turns*np.pi/2)<2e-8
            if turns&1:
                q=qubits[0]
                z^=((x>>np.uint64(q))&np.uint64(1))<<np.uint64(q)
        elif name in ("sx","sxdg"):
            q=qubits[0]
            x^=((z>>np.uint64(q))&np.uint64(1))<<np.uint64(q)
        elif name not in ("x","id","barrier"):
            raise RuntimeError(f"Unsupported compiled operation {name}")
    return np.asarray(maps[::-1],np.uint32).reshape(-1,16),operations

@njit(cache=True)
def evolve_compiled(state,codes,first,second,angles):
    a=state.astype(np.complex128)
    for g in range(len(codes)):
        q=first[g]
        bit=1<<q
        if codes[g]==0:
            p0=np.exp(-.5j*angles[g]);p1=np.exp(.5j*angles[g])
            for i in range(len(a)):
                a[i]*=p1 if i&bit else p0
        elif codes[g]==1:
            for i in range(len(a)):
                if not i&bit:
                    j=i^bit
                    x,y=a[i],a[j]
                    a[i]=(.5+.5j)*x+(.5-.5j)*y
                    a[j]=(.5-.5j)*x+(.5+.5j)*y
        elif codes[g]==2:
            for i in range(len(a)):
                if not i&bit:
                    j=i^bit
                    a[i],a[j]=a[j],a[i]
        elif codes[g]==3:
            target=1<<second[g]
            for i in range(len(a)):
                if i&bit and not i&target:
                    j=i^target
                    a[i],a[j]=a[j],a[i]
    return a

@njit(cache=True)
def parity(value):
    value^=value>>32
    value^=value>>16
    value^=value>>8
    value^=value>>4
    return (0x6996>>(value&15))&1

@njit(cache=True)
def scores(samples,masks,coefficients):
    out=np.zeros(len(samples))
    for i in range(len(samples)):
        value=0.
        for j in range(len(masks)):
            value+=coefficients[j]*(1.-2.*parity(np.uint64(samples[i])&masks[j]))
        out[i]=value
    return out
