"""3D inverse design of the silicon wavelength splitter in the README film.

1.31 um leaves through the upper guide and 1.55 um through the lower one. T[port][wavelength] is the
aperture flux divided by that of a straight guide. About 45 minutes on four CPU cores.
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/film"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
import json,math,os,time
import numpy as np,torch,torch.nn.functional as F
from torchfdtd import AdjointOptions,DifferentiableSimulation,FieldMonitor,Material,Project,Region,Source,SpectrumSettings,Structure
torch.set_num_threads(int(os.environ.get('FILM_THREADS','4')));torch.set_flush_denormal(True)
H=.05; L=3.0; W=.45; YO=.9; T=.2; NSI=3.476; NOX=1.444
SX,SY,SZ=5.2,4.0,1.4
FREQ=[299792458/(w*1e-6) for w in (1.31,1.55)]
def proj(ref=False,steps=1050):
    aps=[('ref',0.)] if ref else [('up',YO),('dn',-YO)]
    return Project(name='3D demultiplexer',region=Region(dimension='3d',size=(SX,SY,SZ),mesh=H,pml_cells=8,steps=steps,precision='float32',backend='cpu',material_sampling='yee'),
      materials=[Material(name='Si',index=NSI)],
      structures=[Structure(id='g',material='Si',center=(0,0,0),size=(1,W,T))],
      sources=[Source(name='in',kind='plane',normal='x',center=(-1.95,0,0),size=(0,W,T),component='Ey',wavelength=1.42,pulse='gaussian',time_definition='standard',pulse_length=6e-15,pulse_offset=15e-15,amplitude=100)],
      monitors=[FieldMonitor(id=n,name=n,normal='x',center=(1.95,y,0),size=(0,.9,.6),inherit_apodization=False,spectrum=SpectrumSettings(sampling='frequency',wavelength_start=1.31,wavelength_stop=1.55,frequency_points=2,apodization='none')) for n,y in aps])
def nodes(p):
    return [torch.tensor(np.array(p.region.mesh_nodes[i][:p.region.shape[i]]),dtype=torch.float32) for i in range(3)]
def background(p,ref=False):
    x,y,z=torch.meshgrid(*nodes(p),indexing='ij'); e=1e-6
    # slab occupies cells with -T/2<=z<T/2 ; oxide below
    slab=(z>=-T/2-e)&(z<T/2-e)
    g=y.abs()<=W/2+e
    if not ref: g=((x<0)&g)|((x>0)&(((y-YO).abs()<=W/2+e)|((y+YO).abs()<=W/2+e)))
    eps=torch.where(z<-T/2-e,NOX**2,1.)
    return torch.where(slab&g,torch.tensor(NSI**2),eps)
def dslices(p):
    n=nodes(p); f=lambda a,h:torch.nonzero(a.abs()<=h-1e-6).flatten()
    xs,ys=f(n[0],L/2),f(n[1],L/2); zs=torch.nonzero((n[2]>=-T/2-1e-6)&(n[2]<T/2-1e-6)).flatten()
    return tuple(slice(int(a[0]),int(a[-1])+1) for a in (xs,ys,zs))
t=torch.arange(-4,5.); K=torch.exp(-t**2/(2*1.5**2)); K=(K[:,None]*K/K.sum()**2)[None,None]
def density(theta,beta):
    r=F.conv2d(F.pad(torch.sigmoid(theta)[None,None],(4,)*4,mode='replicate'),K)[0,0]
    b=beta*.5; return (math.tanh(b)+torch.tanh(beta*(r-.5)))/(2*math.tanh(b))
def material(rho,p,bg):
    e=bg.clone(); xs,ys,zs=dslices(p); e[xs,ys,zs]=(1+(NSI**2-1)*rho)[...,None]; return e
def model(p): return DifferentiableSimulation(p,AdjointOptions(checkpoints=64),observation='plane')
def flux(pl):
    f=pl.fields*1e14; w=pl.weights/pl.weights.max()
    return ((.5*(f[...,1]*f[...,5].conj()-f[...,2]*f[...,4].conj()).real)*w).sum(-1)[:2]
def powers(m,e,inc):
    pl=m(e,FREQ); return torch.stack([flux(pl[n]) for n in ('up','dn')])/inc
def reference(steps=1050):
    p=proj(True,steps)
    with torch.no_grad(): return flux(model(p)(background(p,True),FREQ)['ref'])
def schedule(it):
    """Projection strength and Adam step. The optimiser restarts with smaller steps at iteration 29."""
    if it<29: return (1. if it<14 else 2.**(1+(it-14)//5)),.15
    return (8. if it<37 else 14. if it<42 else 24.),.05
if __name__=='__main__':
    t0=time.time(); inc=reference(); p=proj(); m=model(p); bg=background(p); xs,ys,_=dslices(p)
    th=torch.nn.Parameter(.02*torch.randn(xs.stop-xs.start,ys.stop-ys.start,generator=torch.Generator().manual_seed(3)))
    rhos,hist,betas=[],[],[]; N=47
    for it in range(N+1):
        beta,lr=schedule(it)
        if it in (0,29): opt=torch.optim.Adam([th],lr=lr)
        opt.zero_grad(); rho=density(th,beta); T_=powers(m,material(rho,p,bg),inc)
        r=torch.stack([T_[0,0],T_[1,1]]).clamp_min(1e-5); s=torch.log(r).sum()+.7*torch.log(r/T_.clamp_min(1e-5).sum(0)).sum()
        rhos.append(rho.detach().numpy().copy()); hist.append(T_.tolist()); betas.append(beta)
        print(it,beta,[round(100*v,1) for v in T_.flatten().tolist()],round(time.time()-t0,1),flush=True)
        if it<N: (-s).backward(); opt.step()
    np.savez(OUT/'design.npz',rho=np.array(rhos),T=np.array(hist),beta=betas,theta=th.detach().numpy())
    with torch.no_grad(): b=powers(m,material((rho>.5).float(),p,bg),inc)
    (OUT/'design.json').write_text(json.dumps(dict(T=hist,beta=betas,hard_threshold=b.tolist())))
