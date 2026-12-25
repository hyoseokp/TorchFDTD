"""Record the 3D |E|^2 of the splitter with read-only observers.

python splitter_fields.py cw 4 0 48           steady state of iterations 0 to 47 at both wavelengths
python splitter_fields.py pulse 4 1.31 1.55   a pulse at each wavelength through the last iterate
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/film"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
import time
from unittest.mock import patch
import numpy as np,torch
import splitter_design as d
from torchfdtd import Material,Project,Region,Simulation,Source,Structure
import torchfdtd.cuda_kernels as kernels
def project(SX,SY,steps,src_x,wl,plen,off):
    return Project(name='film',region=Region(dimension='3d',size=(SX,SY,1.4),mesh=d.H,pml_cells=8,steps=steps,snapshot_interval=steps,precision='float32',backend='cpu',material_sampling='yee',cuda_kernel='torch',cuda_monitor_kernel='torch'),
      materials=[Material(name='Si',index=d.NSI)],structures=[Structure(id='g',material='Si',center=(0,0,0),size=(1,d.W,d.T))],
      sources=[Source(name='in',kind='plane',normal='x',center=(src_x,0,0),size=(0,d.W,d.T),component='Ey',wavelength=wl,pulse='gaussian',time_definition='standard',pulse_length=plen,pulse_offset=off,amplitude=100)])
def run(p,rho,every,observe):
    eps=d.material(torch.as_tensor(rho),p,d.background(p)); orig=kernels.configure_cuda_kernel
    def conf(g,choice,**k):
        orig(g,choice,**k); inv=(1/eps)[...,None]
        ip=g.inverse_permittivity; ip[:]=inv if isinstance(ip,torch.Tensor) else inv.numpy()
        up=g.update_H; c=0
        def f():
            nonlocal c
            up(); c+=1
            if c%every==0: observe(c,g.E if isinstance(g.E,torch.Tensor) else torch.from_numpy(np.asarray(g.E)))
        g.update_H=f
    with patch.object(kernels,'configure_cuda_kernel',conf): Simulation(p).run(cuda_graph=False)
def crop(p,x,y,z=(-.35,.6)):
    return [slice(int(a[0]),int(a[-1])+1) for a in (torch.nonzero((n>=l-1e-5)&(n<=h+1e-5)).flatten() for n,(l,h) in zip(d.nodes(p),((-x,x),(-y,y),z)))]
def coll(E,s):  # collocate the staggered E components on the nodes, |E|^2 needs all three
    out=[]
    for k in range(3):
        a=E[s[0],s[1],s[2],k]; t=list(s); t[k]=slice(s[k].start-1,s[k].stop-1); out.append(.5*(a+E[t[0],t[1],t[2],k]))
    return torch.stack(out,-1)
def cw(rho):
    p=project(8.4,d.SY,1350,-3.55,1.42,6e-15,15e-15); s=crop(p,3.2,1.6); dt=p.region.time_step; acc=[0,0]
    w=[2*np.pi*f for f in d.FREQ]
    def ob(c,E):
        e=coll(E,s)
        for k in range(2): acc[k]=acc[k]+e*np.exp(-1j*w[k]*c*dt)
    run(p,rho,5,ob); return np.stack([(abs(a)**2).sum(-1).numpy() for a in acc],-1).astype('float32'),[n[q].numpy() for n,q in zip(d.nodes(p),s)]
def pulse(rho,wl):
    p=project(12.8,4.6,2300,-5.7,wl,26e-15,62e-15); s=crop(p,5.5,1.7); fr=[]
    def ob(c,E): fr.append((coll(E,s)**2).sum(-1).numpy().astype('float32'))
    run(p,rho,6,ob); return np.array(fr),[n[q].numpy() for n,q in zip(d.nodes(p),s)],p.region.time_step*6
if __name__=='__main__':
    torch.set_num_threads(int(sys.argv[2])); D=np.load(OUT/'design.npz')
    if sys.argv[1]=='cw':
        a,b=int(sys.argv[3]),int(sys.argv[4])
        for i in range(a,b):
            t=time.time(); I,ax=cw(D['rho'][i]); np.savez(OUT/f'cw{i:03d}.npz',I=I,x=ax[0],y=ax[1],z=ax[2]); print(i,I.shape,I.max((0,1,2)),time.time()-t,flush=True)
    else:
        rho=D['rho'][-1]
        for wl in map(float,sys.argv[3:]):
            t=time.time(); I,ax,dt=pulse(rho,wl); np.savez(OUT/f'pulse{round(wl*100)}.npz',I=I,x=ax[0],y=ax[1],z=ax[2],dt=dt); print(wl,I.shape,I.max(),time.time()-t,flush=True)
