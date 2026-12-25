"""Convert the recorded fields and layouts into the textures and outlines that film.js reads.

python prepare.py design cw pulse lens      needs scipy, contourpy and scikit-image
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/film"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
import glob,json,os
import numpy as np
from scipy.ndimage import zoom,gaussian_filter,map_coordinates
O=f'{OUT}/data/'; os.makedirs(O,exist_ok=True); H=.05
def wr(name,i,a,g): 
    os.makedirs(O+name,exist_ok=True); a.tofile(f'{O}{name}/{i:04d}.bin'); g.tofile(f'{O}{name}/g{i:04d}.bin')
def rg(I,ref): return np.clip(np.sqrt(I/ref)*255,0,255).astype('uint8').transpose(2,1,0,3).copy()
def glow(I,ref,pad,sig,step):  # padded, blurred, decimated copy used as spilled light
    q=np.pad(I/ref,[(p,p) for p in pad]+[(0,0)]); q=gaussian_filter(q,(*sig,0))[::step[0],::step[1],::step[2]]; return q
def splitset(name,Is,ax,ref):
    pad,sig,step=(12,12,8),(4,4,3),(3,3,2); G=[glow(I,ref,pad,sig,step) for I in Is]; gm=max(g.max() for g in G)
    for i,I in enumerate(Is): wr(name,i,rg(I,ref),np.clip(G[i]/gm*255,0,255).astype('uint8').transpose(2,1,0,3).copy())
    lo=[a[0]-H/2 for a in ax]; hi=[a[-1]+H/2 for a in ax]; g=G[0].shape
    glo=[lo[k]-pad[k]*H for k in range(3)]; ghi=[glo[k]+g[k]*step[k]*H for k in range(3)]
    json.dump(dict(frames=len(Is),ch=2,dim=list(Is[0].shape[:3]),gdim=list(g[:3]),lo=list(map(float,lo)),hi=list(map(float,hi)),glo=list(map(float,glo)),ghi=list(map(float,ghi))),open(O+name+'.json','w'))
def layout(rho,X,Y,up=8):   # density + fixed guides on the 50 nm cells, upsampled for display
    n=rho.shape[0]; nx,ny=round(2*X/H),round(2*Y/H); x=(np.arange(nx)+.5)*H-X; y=(np.arange(ny)+.5)*H-Y
    # node i of the solver covers the cell centred on it; the design nodes are -1.45..1.45
    xs=(np.arange(nx+1))*H-X; ys=np.arange(ny+1)*H-Y; a=np.zeros((nx+1,ny+1))
    w=.45/2+1e-6; g=lambda c:abs(ys-c)<=w
    a[xs<0]=g(0); a[xs>=0]=(g(.9)|g(-.9)); i,j=np.argmin(abs(xs+1.45)),np.argmin(abs(ys+1.45)); a[i:i+n,j:j+n]=rho
    fx=np.linspace(0,nx,nx*up+1); fy=np.linspace(0,ny,ny*up+1); f=map_coordinates(a,np.meshgrid(fx,fy,indexing='ij'),order=1,mode='nearest'); return gaussian_filter(f,.6*up)
def design():
    D=np.load(f'{OUT}/design.npz'); R=D['rho']; B=D['beta']; os.makedirs(O+'design',exist_ok=True)
    for i,r in enumerate(R):
        k=1+.9*np.log2(B[i]); sh=lambda f:np.clip((f-.5)*7+.5,0,1)
        full=sh(layout(np.ones_like(r),3.2,2.0,10)); X_=np.linspace(-3.2,3.2,full.shape[0])[:,None]; Y_=np.linspace(-2,2,full.shape[1])[None]
        guide=sh(layout(np.zeros_like(r),3.2,2.0,10))*(abs(X_)>=1.5)   # crisp fixed guides outside the design square
        e=np.pad(r,14,mode='edge'); q=(np.stack(np.broadcast_arrays(X_,Y_))+1.45)/H+14; d=map_coordinates(gaussian_filter(e,.5),q,order=3,mode='nearest')
        f=np.maximum(guide,full*np.clip((d-.5)*k+.5,0,1)*(abs(X_)<1.6))
        (f.T*65535).astype('uint16').tofile(f'{O}design/h{i:04d}.bin')
    json.dump(dict(frames=len(R),dim=list(f.shape),lo=[-3.2,-2.0],hi=[3.2,2.0],T=D['T'].tolist()),open(O+'design.json','w'))
    import contourpy; f=layout(R[-1],8.,2.0); f[0]=f[-1]=0; x=np.linspace(-8,8,f.shape[0]); x[0]=-40; x[-1]=40
    from contourpy import contour_generator
    from skimage.measure import approximate_polygon
    c=contour_generator(x,np.linspace(-2,2,f.shape[1]),f.T,fill_type='OuterOffset').filled(.5,9.); out=[]
    for pts,off in zip(*c):
        r=[approximate_polygon(pts[off[k]:off[k+1]],.0025)[:-1] for k in range(len(off)-1)]
        out.append(dict(outer=r[0].round(4).tolist(),holes=[h.round(4).tolist() for h in r[1:] if len(h)>3]))
    json.dump(out,open(O+'device.json','w')); print('polygons',len(out),[len(o['outer']) for o in out],[len(o['holes']) for o in out])
def cw():
    F=[np.load(f) for f in sorted(glob.glob(f'{OUT}/cw*.npz'))]; ax=[F[0][k] for k in 'xyz']
    # one fixed reference per wavelength: the median crest of the input guide in the first iterate
    x=ax[0]; q=np.stack([np.quantile(f['I'][x<-2.0].reshape(-1,2),.995,axis=0) for f in F]); ref=np.median(q,0)*1.6; print('ref',ref); splitset('cw',[f['I'] for f in F],ax,ref)
def pulse():
    a,b=[np.load(f'{OUT}/pulse{k}.npz') for k in (131,155)]; dt=float(a['dt'])
    f0=[299.792458/1.31,299.792458/1.55]; out=[]
    for d,f in ((a,f0[0]),(b,f0[1])):
        I=d['I']; I=gaussian_filter(I,(1000/f/2/(dt*1e15)*.55,0,0,0)); out.append(I/np.quantile(I[:,d['x']<-2.5],.9999))
    I=np.stack(out,-1); m=I.max((1,2,3,4)); keep=np.flatnonzero(m>.12*m.max()); print('frames',len(I),keep[0],keep[-1]); I=I[keep[0]:]
    splitset('pulse',list(I),[a[k] for k in 'xyz'],1.4)
def lens():
    E=np.load(f'{OUT}/lens_ex.npy',mmap_mode='r'); A=np.load(f'{OUT}/lens_axes.npz'); x,y,z=A['x'],A['y'],A['z']; dt=float(A['dt'])*1e15; h=.1
    mx=np.array([abs(e).max() for e in E]); n=int(np.max(np.flatnonzero(mx>0)))+1; hi=float(mx.max()); per=1.55/.299792458/dt
    print('frames',n,'peak',hi,'at',mx.argmax(),'period',per); above=np.array([abs(E[i][:,:,z>1.2]).max() for i in range(n)]); ref=above.max()
    P=np.load(f'{OUT}/pillars.npy'); json.dump(P.round(4).tolist(),open(O+'pillars.json','w'))
    # cycle average for the spilled light only
    pad,sig,step=(8,8,6),(4,4,4),(4,4,4); low=[]
    S0=78
    for i in range(n): low.append(glow((E[i]**2)[...,None],ref**2,pad,sig,step)[...,0])
    low=gaussian_filter(np.array(low),(per/2*.6,0,0,0)); gm=np.quantile(low,.9999)
    for i in range(S0,n): wr('lens',i-S0,(np.clip(E[i]/ref,-1,1)*127+128).round().astype('uint8').transpose(2,1,0).copy(),np.clip(low[i]/gm*255,0,255).astype('uint8').transpose(2,1,0).copy())
    lo=[a[0]-h/2 for a in (x,y,z)]; hi=[a[-1]+h/2 for a in (x,y,z)]; glo=[l-p*h for l,p in zip(lo,pad)]; g=low.shape[1:]
    json.dump(dict(frames=n-S0,ch=1,signed=True,dim=list(E.shape[1:]),gdim=list(g),lo=list(map(float,lo)),hi=list(map(float,hi)),glo=list(map(float,glo)),ghi=[float(l+c*4*h) for l,c in zip(glo,g)],pillars=len(P),cells='15.7 million'),open(O+'lens.json','w'))
for a in sys.argv[1:]: globals()[a]()
