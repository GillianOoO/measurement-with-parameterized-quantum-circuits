"""GPU-assisted gradient of the full-space GPD objective, SI VI."""
import ctypes as ct
from ctypes.util import find_library
from pathlib import Path
import os
import time

import numpy as np

HERE = Path(__file__).resolve().parent
# The normal shared-library search path or an explicit NVRTC file can be used.
override = os.getenv("GPD_NVRTC")
if os.name == "nt":
    if override:
        dll_dir = os.add_dll_directory(str(Path(override).resolve().parent))
    rtc = ct.WinDLL(override or "nvrtc64_120_0.dll")
    cuda = ct.WinDLL("nvcuda")
else:
    rtc = ct.CDLL(override or find_library("nvrtc") or "libnvrtc.so.12")
    cuda = ct.CDLL("libcuda.so.1")
ptr = ct.c_void_p


def check(ret):
    if ret:
        raise RuntimeError(f'CUDA status {ret}')


def setup():
    prog = ptr()
    check(rtc.nvrtcCreateProgram(ct.byref(prog), (HERE/'kernel.cu').read_bytes(),b'kernel.cu',0,None,None))
    architecture = os.environ.get("GPD_CUDA_ARCH", "compute_120")
    args = (ct.c_char_p*2)(f"-arch={architecture}".encode(), b"--std=c++17")
    code = rtc.nvrtcCompileProgram(prog,2,args)
    size = ct.c_size_t()
    if code:
        rtc.nvrtcGetProgramLogSize(prog,ct.byref(size))
        msg=ct.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(prog,msg)
        raise RuntimeError(msg.value)
    check(rtc.nvrtcGetPTXSize(prog,ct.byref(size)))
    ptx=ct.create_string_buffer(size.value)
    check(rtc.nvrtcGetPTX(prog,ptx))
    check(cuda.cuInit(0))
    context, mod = ptr(),ptr()
    check(cuda.cuDevicePrimaryCtxRetain(ct.byref(context),0))
    check(cuda.cuCtxSetCurrent(context))
    check(cuda.cuModuleLoadData(ct.byref(mod),ptx))
    def make(name,gx,gy,*buffers):
        fn = ptr()
        check(cuda.cuModuleGetFunction(ct.byref(fn),mod,name.encode()))
        params = (ptr*len(buffers))(*(ct.addressof(p) for p in buffers))
        return lambda: check(cuda.cuLaunchKernel(fn,gx,gy,1,256,1,1,0,None,params,None))
    return make


def alloc(n):
    p=ptr()
    check(cuda.cuMemAlloc_v2(ct.byref(p),ct.c_size_t(n)))
    return p


def upload(dev,x):
    assert x.flags.c_contiguous
    check(cuda.cuMemcpyHtoD_v2(dev,ptr(x.ctypes.data),ct.c_size_t(x.nbytes)))


def fetch(dev,x):
    check(cuda.cuMemcpyDtoH_v2(ptr(x.ctypes.data),dev,ct.c_size_t(x.nbytes)))
    return x


def rotations(angles):
    a,b,g = angles.transpose(2,0,1)*.5
    c,s = np.cos(b), np.sin(b)
    w = np.empty((13,8,2,2),complex)
    w[:,:,0,0] = c*np.cos(g+a)-1j*s*np.sin(g-a)
    w[:,:,0,1] = -s*np.cos(g-a)-1j*c*np.sin(g+a)
    w[:,:,1,0] = -w[:,:,0,1].conj()
    w[:,:,1,1] = w[:,:,0,0].conj()
    return w


class Solver:
    def __init__(self):
        make=setup()
        self.h,self.u,self.b=[alloc(16*256**2) for _ in range(3)]
        self.w,self.d=alloc(16*13*8*4),alloc(8*256)
        self.out,self.grad=alloc(8*312*256),alloc(8*312)
        self.calls=(make('forward',256,1,self.u,self.w),
                    make('product',16,16,self.h,self.u,self.b),
                    make('diagonal',1,1,self.u,self.b,self.d),
                    make('backward',256,1,self.u,self.b,self.d,self.w,self.out),
                    make('reduce_grad',2,1,self.out,self.grad))

    def start(self,h):
        assert h.shape==(256,256)
        upload(self.h,np.ascontiguousarray(h.T,dtype=complex))

    def gradient(self,angles):
        assert angles.shape==(13,8,3)
        upload(self.w,rotations(angles))
        for f in self.calls:
            f()
        axes=fetch(self.grad,np.empty_like(angles,dtype=float))
        x,y,z=axes.transpose(2,0,1)
        _,beta,gamma=angles.transpose(2,0,1)
        cg,sg=np.cos(gamma),np.sin(gamma)
        return np.stack((np.cos(beta)*x+np.sin(beta)*(sg*y-cg*z),cg*y+sg*z,x),axis=-1)

    def outputs(self):
        return fetch(self.u,np.empty((256,256),complex)).T.copy(),fetch(self.d,np.empty(256))

    def fit(self,h,theta0):
        self.start(h)
        theta=theta0.astype(float)
        m,v=np.zeros_like(theta),np.zeros_like(theta)
        for step in range(1,601):
            grad=self.gradient(theta)
            m=.9*m+.1*grad
            v=.999*v+.001*grad**2
            theta-=.01*m/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-8)
        self.gradient(theta)
        u,d=self.outputs()
        r=h-u.conj().T@(d[:,None]*u)
        assert np.max(abs(u@u.conj().T-np.eye(256)))<1e-12
        return theta,u,d,(r+r.conj().T)/2


if __name__=='__main__':
    solver=Solver()
    h=np.load(HERE/'inputs/H4_target_state.npz')['target']
    solver.start(h)
    rng=np.random.default_rng(7)
    a=rng.normal(size=(13,8,3))
    g=solver.gradient(a)
    u,d=solver.outputs()
    print('rotation diagonal', np.max(abs(d-np.diag(u@h@u.conj().T))))
    def objective(t):
        solver.gradient(t)
        dd=fetch(solver.d,np.empty(256))
        return -dd@dd
    start=time.perf_counter()
    k=1e-5
    err=np.array([abs(g.ravel()[i]-(objective(a+k*e)-objective(a-k*e))/(2*k))
                  for i,e in enumerate(np.eye(312).reshape(312,13,8,3))])
    print('Maximum error across 312 gradient components', err.max())
    assert err.max()<1e-6
