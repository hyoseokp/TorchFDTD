"""Pillar library, 448-pillar metalens and its recorded 3D pulse for the README film.

python metalens_field.py lib    transmission of the unit cells
python metalens_field.py run    choose the pillars, run the full lens and record Ex
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/film"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
import math,time
from unittest.mock import patch
import numpy as np,torch
from torchfdtd import Boundaries,BoundaryFace,FieldMonitor,Material,Project,Region,Simulation,Source,Structure
import torchfdtd.cuda_kernels as kernels
from torchfdtd.solver import field_axes
torch.set_flush_denormal(True)
H=.05;P=.5;HP=1.0;N=3.48;NOX=1.444;R=6.0;F=6.0;LAM=1.55
mats=[Material(name='Si',index=N),Material(name='Oxide',index=NOX)]
common=dict(mesh=H,pml_cells=10,precision='float32',backend='cpu',material_sampling='yee',cuda_kernel='torch',cuda_monitor_kernel='torch')
def cell(r):
    z=6.; per=BoundaryFace(kind='periodic')
    st=[Structure(id='sub',material='Oxide',center=(0,0,-2.5),size=(4,4,5.))]
    if r: st.append(Structure(id='p',kind='circle',material='Si',center=(0,0,HP/2),radius=r,size=(1,1,HP)))
    return Project(name='cell',region=Region(dimension='3d',size=(P,P,z),steps=1600,snapshot_interval=1600,boundaries=Boundaries(x_min=per,x_max=per,y_min=per,y_max=per),**common),materials=mats,structures=st,
      sources=[Source(kind='plane',normal='z',component='Ex',center=(0,0,-1.6),size=(P,P,0),wavelength=LAM,pulse_cycles=6,time_definition='cycles')],
      monitors=[FieldMonitor(id='o',name='o',normal='z',center=(0,0,1.8),size=(P,P,0),record_fields=('Ex',),record_poynting=(),record_flux=False,spectrum=dict(sampling='custom',custom_frequencies_hz=[299792458/(LAM*1e-6)],apodization='none'))])
def library():
    torch.set_num_threads(1); radii=[0,.08,.09,.1,.11,.12,.13,.14,.15,.16,.17,.18,.19,.2]; out=[]
    for r in radii:
        m=Simulation(cell(r)).run().field_monitor('o'); out.append(np.mean(np.asarray(m['fields'])[0]))
    out=np.array(out); t=out[1:]/out[0]
    np.savez(OUT/'lib.npz',r=radii[1:],t=t)
    for r,v in zip(radii[1:],t): print(r,round(abs(v),3),round(np.degrees(np.angle(v)),1))
def pillars():
    d=np.load(OUT/'lib.npz'); out=[]
    g=(np.arange(-12,12)+.5)*P
    for x in g:
        for y in g:
            q=math.hypot(x,y)
            if q>R: continue
            want=-2*math.pi/LAM*(math.hypot(q,F)-F)
            out.append((x,y,want))
    a=np.array(out); fine=np.arange(d['r'][0],d['r'][-1]+1e-9,.0025); ph=np.interp(fine,d['r'],np.unwrap(np.angle(d['t']))); am=np.interp(fine,d['r'],abs(d['t']))
    # pick the global phase offset with the best total field at the focus
    best=None
    for o in np.linspace(0,2*np.pi,48,endpoint=False):
        err=abs(am[None]*np.exp(1j*ph[None])-np.exp(1j*(a[:,2:3]+o))); k=err.argmin(1); s=abs((am[k]*np.exp(1j*(ph[k]-a[:,2]-o))).sum())
        if best is None or s>best[0]: best=(s,fine[k])
    print('pillars',len(a),'ideal fraction',best[0]/len(a)); return np.c_[a[:,:2],best[1]]
def run():
    torch.set_num_threads(2); pl=pillars(); np.save(OUT/'pillars.npy',pl)
    z0,z1=-1.6,9.0; zc=(z0+z1)/2   # shift: device frame z -> z-zc
    S=(13.6,13.6,z1-z0)
    st=[Structure(id='sub',material='Oxide',center=(0,0,-2.5-zc),size=(20,20,5.))]+[Structure(id=f'p{i}',kind='circle',material='Si',center=(x,y,HP/2-zc),radius=r,size=(1,1,HP)) for i,(x,y,r) in enumerate(pl)]
    p=Project(name='Metalens film',region=Region(dimension='3d',size=S,steps=1250,snapshot_interval=1250,**common),materials=mats,structures=st,
      sources=[Source(kind='plane',normal='z',component='Ex',center=(0,0,-.9-zc),size=(12,12,0),wavelength=LAM,pulse_cycles=4,time_definition='cycles')])
    p.save(OUT/'lens-project.json'); print(p.region.shape,p.region.time_step,flush=True)
    ax=field_axes(p.region,'Ex'); sl=[]
    for a,(l,h) in zip(ax,((-6.1,6.1),(-6.1,6.1),(-.5-zc,8.4-zc))):
        i=np.flatnonzero((a>=l)&(a<=h)); sl.append(slice(int(i[0]),int(i[-1])+1,2))
    E=5; shape=[len(a[s]) for a,s in zip(ax,sl)]; n=p.region.steps//E
    out=np.lib.format.open_memmap(OUT/'lens_ex.npy',mode='w+',dtype='float32',shape=(n,*shape)); print(out.shape,flush=True)
    np.savez(OUT/'lens_axes.npz',x=ax[0][sl[0]],y=ax[1][sl[1]],z=ax[2][sl[2]]+zc,dt=p.region.time_step*E)
    orig=kernels.configure_cuda_kernel
    def conf(grid,choice,**k):
        orig(grid,choice,**k); up=grid.update_H; c=0
        def f():
            nonlocal c
            up(); c+=1
            if c%E==0: 
                v=grid.E[sl[0],sl[1],sl[2],0]; out[c//E-1]=v.numpy() if hasattr(v,'numpy') else v
        grid.update_H=f
    t=time.time()
    with patch.object(kernels,'configure_cuda_kernel',conf):
        Simulation(p).run(cuda_graph=False,progress=lambda i: print(i['step'],round(time.time()-t),flush=True) if i['step']%100<2 else None)
    out.flush(); print('done',abs(out).max(),time.time()-t)
{'lib':library,'run':run}[sys.argv[1]]()
