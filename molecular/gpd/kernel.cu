// Eight-qubit GPD. Each circuit block evolves one column with a thread per row.
// Complex numbers are stored as two contiguous doubles. U and UH are transposed.
struct C { double r,i; };
__device__ C mul(C a,C b){return {a.r*b.r-a.i*b.i,a.i*b.r+a.r*b.i};}
__device__ C add(C a,C b){return {a.r+b.r,a.i+b.i};}
__device__ C cj(C a){return {a.r,-a.i};}
__device__ C scale(double a,C b){return {a*b.r,a*b.i};}
__device__ C turn(C v,int k){
    switch(k&3){case 1:return {-v.i,v.r};case 2:return {-v.r,-v.i};
      case 3:return {v.i,-v.r};default:return v;}
}
__device__ int perm(int i,int l,int &phase){
    int j=i; phase=0;
    for(int q=l&1;q<8;q+=2){
        int a=128>>q,b=128>>((q+1)&7);
        if(bool(i&a)!=bool(i&b)){j^=a|b;phase++;}
    }
    return j;
}
extern "C" __global__ void forward(C* U, const C* W){
    __shared__ C s[256];
    int i=threadIdx.x,t=blockIdx.x;
    C a={double(i==t),0};
    for(int l=0;l<13;l++){
        if(l){
            int phase; int j=perm(i,l,phase);
            __syncthreads(); s[i]=a; __syncthreads();
            a=turn(s[j],phase);
        }
        for(int q=0;q<8;q++){
            int mask=128>>q;
            const C* w=W+4*(8*l+q)+2*bool(i&mask);
            __syncthreads(); s[i]=a; __syncthreads();
            a=add(mul(w[0],s[i&~mask]),mul(w[1],s[i|mask]));
        }
    }
    U[256*t+i]=a;
}
// Tiled multiply B^T = H^T U^T
extern "C" __global__ void product(const C* Ht,const C* U,C* B){
    __shared__ C x[16][17],y[16][17];
    int a=threadIdx.x&15,b=threadIdx.x>>4,i=16*blockIdx.x+a,t=16*blockIdx.y+b;
    C p={0.,0.};
    for(int k=0;k<256;k+=16){
        x[b][a]=Ht[256*t+k+a]; y[b][a]=U[256*(k+b)+i]; __syncthreads();
        #pragma unroll
        for(int j=0;j<16;j++) p=add(p,mul(x[b][j],y[j][a]));
        __syncthreads();
    }
    B[t*256+i]=p;
}
extern "C" __global__ void diagonal(const C* U,const C* B,double *d){
    int i=threadIdx.x;
    double p=0;
    for(int t=0;t<256;t++) p+=mul(cj(U[256*t+i]),B[256*t+i]).r;
    d[i]=p;
}
__device__ double warp_sum(double a){
    for(int stride=16;stride>0;stride/=2) a+=__shfl_down_sync(0xffffffff,a,stride);
    return a;
}
extern "C" __global__ void backward(const C* U,const C* B,const double *d,
                                   const C* W,double *out){
    __shared__ C u[256], v[256];
    __shared__ double tmp[8][24];
    int i=threadIdx.x,t=blockIdx.x;
    C a=U[256*t+i],b=scale(-4*d[i],B[256*t+i]);
    for(int l=12;l>=0;l--){
        __syncthreads(); u[i]=a; v[i]=b; __syncthreads();
        for(int q=0;q<8;q++){
            int mask=128>>q;
            double sign=(i&mask)?-1.:1.;
            C pair=mul(cj(b),u[i^mask]);
            double x=warp_sum(0.5*pair.i);
            double y=warp_sum(-0.5*sign*pair.r);
            double z=warp_sum(0.5*sign*mul(cj(b),a).i);
            if(!(i&31)){tmp[i>>5][3*q]=x;tmp[i>>5][3*q+1]=y;tmp[i>>5][3*q+2]=z;}
        }
        __syncthreads();
        if(i<24){double val=0;for(int j=0;j<8;j++) val+=tmp[j][i];out[t*312+l*24+i]=val;}
        if(!l)break;
        for(int q=7;q>=0;q--){
            int mask=128>>q;
            const C* w=W+4*(8*l+q)+bool(i&mask);
            C left=cj(w[0]),right=cj(w[2]);
            a=add(mul(left,u[i&~mask]),mul(right,u[i|mask]));
            b=add(mul(left,v[i&~mask]),mul(right,v[i|mask]));
            __syncthreads();u[i]=a;v[i]=b;__syncthreads();
        }
        int phase; int j=perm(i,l,phase);
        a=turn(u[j],-phase); b=turn(v[j],-phase);
    }
}
extern "C" __global__ void reduce_grad(const double *out,double *g){
    int i=threadIdx.x+256*blockIdx.x;
    if(i>=312)return;
    double p=0; for(int t=0;t<256;t++) p+=out[t*312+i]; g[i]=p;
}
