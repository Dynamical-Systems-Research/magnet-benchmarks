"""Wave 2B sector FEM. SI internally; results are modeled, not coupon evidence.

The nonlinear material law is evaluated at the three degree-2 triangle
quadrature points. Residuals use updated coefficients and MPC reduction.
All integrals use the same degree-2 measure. No mixed quadrature forms.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import ctypes
from pathlib import Path
import numpy as np
import gmsh
import basix
import basix.ufl
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, geometry
from dolfinx.io import gmshio
from dolfinx.fem.petsc import set_bc
import dolfinx_mpc
from scipy.interpolate import PchipInterpolator
from scipy.special import expit
from scipy.optimize import brentq
from magnet_benchmarks.curves import MU0, AlignedCurveModel
from materials_model import baselines, NativeMaterial, LoopModel
from viewer_pipeline import gl80_solver
from viewer_pipeline.fem import STEEL, cells, centroids, coefficient, assign, at_cells, sector_constraint, boundary_bc

N49 = "N49M_0HRE"
SM = "Sm2Co17_35e"  # actual maintained Track 1 dictionary spelling
UH = "N42UH_Dy"
SH = "N48SH_Dy"
H = "N48H_0HRE"

@dataclass(frozen=True)
class Case:
    arch: str
    topology: str
    tm_mm: float
    bi_mm: float = 0.
    sleeve_mm: float = 0.
    radial: str = N49
    tangential: str = N49
    alpha: float = .5
    seam_mm: float = .1
    skin_mm: float = .02
    refine: int = 1
    pose_deg_e: float = 0.
    constraint: str = "fixed_thickness"
    turns_override: int | None = None

    @property
    def outer(self): return self.arch in ("gl80_outrunner","analytic")
    @property
    def pp(self): return 1 if self.arch=="analytic" else 21 if self.outer else 5
    @property
    def sector(self): return math.pi/3 if self.arch=="gl80_outrunner" else math.pi
    @property
    def stack(self): return .01 if self.outer else .04
    @property
    def mag(self):
        return (20.,40.) if self.arch=="analytic" else (41., 41.+self.tm_mm) if self.outer else (35.-self.sleeve_mm-self.tm_mm,35.-self.sleeve_mm)
    @property
    def gap(self): return (15.,19.) if self.arch=="analytic" else (40.3,41.) if self.outer else (35.,35.6)
    @property
    def enclosure(self): return (.2,100.) if self.arch=="analytic" else (26.,48.) if self.outer else (22.,56.)
    @property
    def R20(self): return gl80_solver.GEOMETRY["R_phase_ohm"] if self.outer else .18
    @property
    def turns(self):
        if self.turns_override is not None:return int(self.turns_override)
        if self.outer: return 25
        # Six double-side tooth coils per sector, four series coils per phase.
        # A declared mean turn length includes 2*stack and 2*mean coil spans.
        side_area=.5*(.047**2-.0364**2)*math.radians(15*(1-.45))
        mean_turn_length=.08+2*.0417*math.radians(30)
        return round(math.sqrt(self.R20*.45*side_area/(4*1.72e-8*mean_turn_length)))

@lru_cache(None)
def material(name, damaged):
    m=baselines()[name]
    if not damaged:return m
    if isinstance(m,NativeMaterial):
        return replace(m,model=AlignedCurveModel(replace(m.model.state,alpha_k_base=.5*m.model.state.alpha_k_base)))
    return replace(m,hc20=.5*m.hc20)

def recoil(m,T):
    if isinstance(m,NativeMaterial): return float(m.model.intrinsic_params_at_T(T)["mu_rec"])
    return float(m.mu_rec)

# Explicit ABI, including nullable history/guess pointers. No silent fallback.
_LIB_PATH=Path(__file__).with_name("wave2b_constitutive.so")
try:
    _C=ctypes.CDLL(str(_LIB_PATH))
except OSError as exc:
    raise RuntimeError(f"Missing/unloadable {_LIB_PATH}; compile wave2b_constitutive.c in gibbs-science:v1.2 using gcc -O3 -march=native -shared -fPIC ... -lm") from exc
_I=ctypes.c_int
_D=ctypes.c_double
_P=ctypes.POINTER(_D)

def _bind(name,args,restype=None):
    fn=getattr(_C,name);fn.argtypes=args;fn.restype=restype;return fn

_native_probs=_bind("native_probs",[_I,_I,_P,_P,_P,_P,_D,_D,_P])
_native_eval=_bind("native_eval",[_I,_I]+[_P]*6+[_D]*5+[_P]*2)
_native_invert=_bind("native_invert_batch",[_I,_I]+[_P]*7+[_D]*6+[_P]*2,_I)
_native_tangent=_bind("native_tangent_batch",[_I,_I]+[_P]*7+[_D]*5+[_P]*2)
_loop_switched=_bind("loop_switched",[_I,_P,_P]+[_D]*8+[_P])
_loop_eval=_bind("loop_eval",[_I]+[_P]*3+[_D]*8+[_P]*2)
_loop_invert=_bind("loop_invert_batch",[_I]+[_P]*4+[_D]*9+[_P]*2,_I)
_loop_tangent=_bind("loop_tangent_batch",[_I]+[_P]*4+[_D]*8+[_P]*2)

def _arr(a):
    return np.ascontiguousarray(a,dtype=np.float64)

def _ptr(a):
    # No allocation here: the caller must own a live contiguous array.
    if a is None:return None
    assert isinstance(a,np.ndarray) and a.dtype==np.float64 and a.flags.c_contiguous
    return a.ctypes.data_as(_P)

@lru_cache(None)
def native_params(m,T):
    model=m.model
    assert model._f_skin==0.0, "explicit cut-face skin must not be mixed a second time"
    prm=model.intrinsic_params_at_T(T)
    H0=_arr(model._alpha_bulk_k*prm["alpha_T_mult"]*prm["HA_T_A_m"]
            -model._neff_k*(prm["Js_T"]/MU0))
    theta=_arr(model._theta_grain_k);weights=_arr(model._w_base)
    G=len(H0)
    assert theta.shape==weights.shape==H0.shape==(G,)
    width=max(.012*float(np.median(np.maximum(H0,0.))),4000.)
    return (G,H0,theta,weights,width,float(model.state.pinning_fraction),
            float(prm["HA_T_A_m"]),float(prm["jr_ideal_T"]),float(prm["mu_rec"]))

@lru_cache(None)
def loop_params(m,T,width_scale=1.0):
    assert isinstance(m,LoopModel)
    assert width_scale>=1.0
    br=float(m.br(T));scale=float(m.hc(T))
    _,w=m._shape()
    w*=width_scale
    pc=max((1-MU0*(m.mu_rec-1)*scale/br)/2,1e-12)
    le=1/w
    arg=(1-np.exp(-le))/pc-1
    if arg<=0.:
        raise RuntimeError(f"nonconvergence: no real LoopModel calibration at width_scale={width_scale:g}")
    c=w*(le+np.log(arg))
    p0=float(expit(-c/w))
    return tuple(map(float,(br,scale,c,w,p0,m.pinning_fraction,m.anisotropy_T(T),m.mu_rec)))

def retained_hot(m,history):
    """Freeze exact per-grain (or per-loop) switched probabilities once."""
    if history is None:return None
    T,hp,ht=history
    hp,ht=np.broadcast_arrays(np.asarray(hp,float),np.asarray(ht,float))
    hp=_arr(hp.ravel());ht=_arr(ht.ravel());N=len(hp)
    if isinstance(m,NativeMaterial):
        G,H0,theta,weights,width,pin,HA,jr,mu=native_params(m,T)
        hot=np.empty((N,G),dtype=np.float64)
        _native_probs(N,G,_ptr(hp),_ptr(ht),_ptr(H0),_ptr(theta),width,pin,_ptr(hot))
    else:
        hot=np.empty(N,dtype=np.float64)
        _loop_switched(N,_ptr(hp),_ptr(ht),*loop_params(m,T),_ptr(hot))
    return hot

def c_eval(m,h,p,T,retained=None):
    h,p=np.broadcast_arrays(np.asarray(h,float),np.asarray(p,float))
    shape=h.shape;h=_arr(h.ravel());p=_arr(p.ravel());N=len(h)
    j=np.empty(N);fs=np.empty(N)
    if retained is not None:retained=_arr(retained)
    if isinstance(m,NativeMaterial):
        G,H0,theta,weights,width,pin,HA,jr,mu=native_params(m,T)
        if retained is not None:assert retained.shape==(N,G)
        _native_eval(N,G,_ptr(h),_ptr(p),_ptr(retained),_ptr(H0),_ptr(theta),_ptr(weights),
                     width,pin,HA,jr,mu,_ptr(j),_ptr(fs))
    else:
        if retained is not None:assert retained.shape==(N,)
        _loop_eval(N,_ptr(h),_ptr(p),_ptr(retained),*loop_params(m,T),_ptr(j),_ptr(fs))
    return j.reshape(shape),fs.reshape(shape)

def python_jlaw(m,h,p,T,history=None):
    """Independent maintained Python reference, used only in parity tests."""
    if history is None:return m.J_descending(h,T,p)
    th,hf,pf=history
    return m.J_return(h,T,excursion_T_C=th,excursion_H_parallel_A_m=hf,
                      excursion_H_perp_A_m=pf,return_H_perp_A_m=p)

def jlaw(m,h,p,T,history=None):
    if history is not None:
        th,hf,pf=history
        h,p,hf,pf=np.broadcast_arrays(h,p,hf,pf)
        history=(th,hf,pf)
    return c_eval(m,h,p,T,retained_hot(m,history))[0]

def invert(m,b,p,T,history=None,guess=None,tol=1e-9,*,retained=None,width_scale=1.0):
    """C safeguarded inversion; width homotopy affects only the current law."""
    assert width_scale>=1.0
    b,p=np.broadcast_arrays(np.asarray(b,float),np.asarray(p,float))
    shape=b.shape;b=_arr(b.ravel());p=_arr(p.ravel());N=len(b)
    initial=None if guess is None else _arr(np.broadcast_to(guess,shape).ravel())
    if retained is None and history is not None:
        th,hf,pf=history
        retained=retained_hot(m,(th,np.broadcast_to(hf,shape),np.broadcast_to(pf,shape)))
    h=np.empty(N);j=np.empty(N)
    if retained is not None:retained=_arr(retained)
    if isinstance(m,NativeMaterial):
        G,H0,theta,weights,width,pin,HA,jr,mu=native_params(m,T)
        if retained is not None:assert retained.shape==(N,G)
        status=_native_invert(N,G,_ptr(b),_ptr(p),_ptr(retained),_ptr(initial),
                              _ptr(H0),_ptr(theta),_ptr(weights),width*width_scale,pin,HA,jr,mu,tol,_ptr(h),_ptr(j))
    else:
        if retained is not None:assert retained.shape==(N,)
        status=_loop_invert(N,_ptr(b),_ptr(p),_ptr(retained),_ptr(initial),*loop_params(m,T,width_scale),tol,_ptr(h),_ptr(j))
    if status or not np.isfinite(h).all() or not np.isfinite(j).all() or np.max(abs(MU0*h+j-b),initial=0)>tol+1e-14:
        raise RuntimeError("constitutive closure not met")
    return h.reshape(shape),j.reshape(shape)

def c_tangent(m,h,p,j,T,retained,width_scale=1.0):
    assert width_scale>=1.0
    h=_arr(h);p=_arr(p);j=_arr(j)
    assert h.ndim==1 and h.shape==p.shape==j.shape
    N=len(h);nu=np.empty(N);cross=np.empty(N)
    if retained is not None:retained=_arr(retained)
    if isinstance(m,NativeMaterial):
        G,H0,theta,weights,width,pin,HA,jr,mu=native_params(m,T)
        if retained is not None:assert retained.shape==(N,G)
        _native_tangent(N,G,_ptr(h),_ptr(p),_ptr(j),_ptr(retained),
                        _ptr(H0),_ptr(theta),_ptr(weights),width*width_scale,pin,HA,jr,mu,_ptr(nu),_ptr(cross))
    else:
        if retained is not None:assert retained.shape==(N,)
        _loop_tangent(N,_ptr(h),_ptr(p),_ptr(j),_ptr(retained),*loop_params(m,T,width_scale),_ptr(nu),_ptr(cross))
    return nu,cross

def direct_knee(m,T,psi_deg):
    """Total opposing-field magnitude at J=0.9 J(0,T)."""
    psi=np.asarray(psi_deg,float);ang=np.radians(psi)
    lo=np.zeros_like(psi);hi=np.full_like(psi,5e6)
    target=.9*m.J_descending(0.,T)
    for _ in range(30):
        mid=(lo+hi)/2;z=jlaw(m,-mid*np.cos(ang),mid*np.sin(ang),T)
        lo=np.where(z>target,mid,lo);hi=np.where(z>target,hi,mid)
    return (lo+hi)/2

@lru_cache(None)
def knee_lookup(m,T):
    """41 initial angles, adaptively refine only if 0.5 kA/m fails."""
    angles=np.linspace(0.,90.,41)
    for _ in range(7):
        vals=direct_knee(m,T,angles)
        spline=PchipInterpolator(angles,vals,extrapolate=False)
        mids=(angles[1:]+angles[:-1])/2
        error=abs(spline(mids)-direct_knee(m,T,mids))
        bad=error>200.  # stricter than the independent 500 A/m test
        if not bad.any():return spline
        # Include immediate neighbours to maintain PCHIP slope resolution.
        expand=bad.copy();expand[:-1]|=bad[1:];expand[1:]|=bad[:-1]
        angles=np.sort(np.r_[angles,mids[expand]])
    # Preserve correctness for pathological knee curves.
    return lambda a:direct_knee(m,T,a)

def steel_nu(b):
    h,flux=map(np.asarray,STEEL["M19"])
    spline=steel_nu.spline
    b=np.maximum(np.asarray(b),1e-9)
    return (spline(np.minimum(b,flux[-1]))+np.maximum(b-flux[-1],0)/MU0)/b
steel_nu.spline=PchipInterpolator(STEEL["M19"][1],STEEL["M19"][0])
steel_nu.derivative=steel_nu.spline.derivative()

def blocks(c):
    """Angular boundaries include conformal air seams and both cut skins.
    Each block is uniformly magnetized about its own local radial direction.
    """
    pitch=math.pi/c.pp; pose=math.radians(c.pose_deg_e)/c.pp
    mid=sum(c.mag)/2
    s=(0. if c.topology=="radial_spm" else c.seam_mm)/(2*mid); k=c.skin_mm/mid
    radial=c.topology=="radial_spm"
    n=1 if radial else (4 if "4seg" in c.topology else 2)
    out=[]
    # Blocks centered on integer pole center, then on positive oblique/tangent.
    for pole in range(-c.pp-3,c.pp+4):
        for seg in range(n):
            theta=pose+(pole+seg/n)*pitch
            frac=5/6 if radial else (c.alpha if n==2 and seg==0 else 1-c.alpha if n==2 else 1/n)
            half=pitch*frac/2
            left,right=theta-half+s,theta+half-s
            if right<=-c.sector/2 or left>=c.sector/2: continue
            if right-left<=2*k: raise ValueError("skin wider than magnet")
            angle=theta+(1 if c.outer else -1)*seg*math.pi/n+pole*math.pi
            grade=c.radial if seg==0 else c.tangential
            out.append((left,right,theta,angle,grade,seg))
    return out

def build(c):
    """Polar CAD patches sharing all curve IDs. Sector rays have matching nodes.
    One angular division through skins and seams at r=1, two at r=2.
    Cut-face thickness is specified at mean magnet radius (wedged strips).
    """
    bs=blocks(c); mi,mo=c.mag; gi,go=c.gap; ei,eo=c.enclosure
    tooth_pitch=math.radians(10 if c.outer else 30)
    tooth_frac,shoe_frac=(30/84,54/84) if c.outer else (.45,.72)
    stat=(29.,31.504,39.8,40.3) if c.outer else (35.6,36.4,47.,52.)
    if c.arch=="analytic": stat=(2.,7.,12.,14.)
    back=(mo,mo+c.bi_mm) if c.outer else (mi-c.bi_mm,mi)
    sleeve=(back[1],back[1]+c.sleeve_mm) if c.outer else (mo,35.)
    rot_r=(*back,*sleeve,mi,mo)
    radii=sorted(set(x for x in (ei,eo,*stat,*rot_r,gi,go,(gi+go)/2) if ei<=x<=eo))
    assert radii[0]==ei and radii[-1]==eo
    cuts=[-c.sector/2,c.sector/2]
    for j in range(-4,5):
        t=j*tooth_pitch
        cuts.extend([t,t-tooth_pitch/2,t+tooth_pitch/2,
                     t-tooth_pitch*tooth_frac/2,t+tooth_pitch*tooth_frac/2,
                     t-tooth_pitch*shoe_frac/2,t+tooth_pitch*shoe_frac/2])
    skin=c.skin_mm/((mi+mo)/2)
    for l,r,*_ in bs: cuts.extend([l,l+skin,r-skin,r])
    cuts=sorted(set(round(t,12) for t in cuts if -c.sector/2-1e-10<=t<=c.sector/2+1e-10))
    cuts[0],cuts[-1]=-c.sector/2,c.sector/2
    def classify(r,t):
        if c.arch=="analytic":
            if mi<r<mo:return ("mag",0.,N49,0,False,-c.sector/2,c.sector/2)
            if stat[0]<r<stat[3]:return ("coil",)
            if gi<r<go:return ("gap",)
            return ("air",)
        tooth=math.floor(t/tooth_pitch+.5)
        q=abs(t/tooth_pitch-tooth)
        if c.outer:
            iron=stat[0]<r<stat[1] or stat[1]<r<stat[2] and q<tooth_frac/2 or stat[2]<r<stat[3] and q<shoe_frac/2
            coil=stat[1]<r<stat[2] and q>tooth_frac/2
        else:
            iron=stat[2]<r<stat[3] or stat[1]<r<stat[2] and q<tooth_frac/2 or stat[0]<r<stat[1] and q<shoe_frac/2
            coil=stat[1]<r<stat[2] and q>tooth_frac/2
        if iron:return ("steel",)
        if coil:return ("coil",)
        if back[0]<r<back[1]:return ("back",)
        if sleeve[0]<r<sleeve[1]:return ("sleeve",)
        if mi<r<mo:
            for left,right,theta,angle,grade,seg in bs:
                if left<t<right:return ("mag",angle,grade,seg,min(t-left,right-t)<skin,left,right)
            return ("adhesive",)
        if gi<r<go:return ("gap",)
        return ("air",)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal",0)
        gmsh.model.add("sector")
        geo=gmsh.model.geo
        center=geo.addPoint(0,0,0)
        p={(i,j):geo.addPoint(r*.001*math.cos(t),r*.001*math.sin(t),0)
           for i,r in enumerate(radii) for j,t in enumerate(cuts)}
        ar={}; rd={}; specs={}
        r_mid=(mi+mo)/2
        h_theta={"gl80_outrunner":.70,"qdd_inrunner_12s10p":1.40,"analytic":0.70}[c.arch]
        for i,r in enumerate(radii):
            for j,(l,h) in enumerate(zip(cuts,cuts[1:])):
                edge=geo.addCircleArc(p[i,j],center,p[i,j+1]);ar[i,j]=edge
                arc_mm=r_mid*(h-l)
                # Shared angular counts on every radius preserve conformality.
                divisions=1 if arc_mm<=.15 else max(1,math.ceil(arc_mm/h_theta))
                specs[edge]=divisions*c.refine+1
        for i,(l,h) in enumerate(zip(radii,radii[1:])):
            width=h-l
            if mi<=l and h<=mo:
                divisions=max(3,math.ceil(width/.50))
            elif gi<=l and h<=go:
                divisions=max(2,math.ceil(width/.35))
            elif any(a<=l and h<=b for a,b in ((stat[0],stat[-1]),back,sleeve)):
                divisions=max(1,math.ceil(width/2.0))
            else:
                divisions=max(1,math.ceil(width/4.0))
            for j in range(len(cuts)):
                edge=geo.addLine(p[i,j],p[i+1,j]);rd[i,j]=edge
                specs[edge]=divisions*c.refine+1
        groups={}
        for i,(lo,hi) in enumerate(zip(radii,radii[1:])):
            for j,(l,h) in enumerate(zip(cuts,cuts[1:])):
                loop=geo.addCurveLoop([ar[i,j],rd[i,j+1],-ar[i+1,j],-rd[i,j]])
                surf=geo.addPlaneSurface([loop])
                key=classify((lo+hi)/2,(l+h)/2)
                groups.setdefault(key,[]).append(surf)
        geo.synchronize()
        for edge,n in specs.items():gmsh.model.mesh.setTransfiniteCurve(edge,n)
        for i,(key,surfs) in enumerate(groups.items(),1):
            gmsh.model.addPhysicalGroup(2,surfs,i)
            for srf in surfs:gmsh.model.mesh.setTransfiniteSurface(srf)
        gmsh.model.mesh.generate(2)
        domain,tags,_=gmshio.model_to_mesh(gmsh.model,MPI.COMM_SELF,0,gdim=2)
    finally: gmsh.finalize()
    labels=np.zeros(len(cells(domain)),int);labels[tags.indices]=tags.values
    assert np.all(labels)
    keys=list(groups)
    return domain,labels,keys

def weighted_quantile(v,w,q):
    o=np.argsort(v);return float(np.interp(q,np.cumsum(w[o])/w.sum(),v[o]))

class Engine:
    def __init__(self,c):
        self.c=c; self.mesh,self.labels,self.keys=build(c)
        mesh=self.mesh; self.xy=centroids(mesh)[:,:2]
        x=mesh.geometry.x[mesh.geometry.dofmap][:,:,:2]
        e1 = x[:, 1] - x[:, 0]; e2 = x[:, 2] - x[:, 0]
        self.area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2.0
        self.r=np.linalg.norm(self.xy,axis=1);self.theta=np.arctan2(self.xy[:,1],self.xy[:,0])
        names=np.array([self.keys[i-1][0] for i in self.labels])
        self.names=names;self.steel=np.isin(names,["steel","back"]);self.mag=names=="mag";self.coil=names=="coil"
        self.e=np.zeros_like(self.xy);self.seg=np.full(len(names),-1);self.skin=np.zeros(len(names),bool)
        self.corner=self.skin.copy();self.groups={}
        for i,key in enumerate(self.keys,1):
            if key[0]!="mag":continue
            _,angle,grade,seg,skin,l,r=key
            idx=np.flatnonzero(self.labels==i)
            self.e[idx]=[math.cos(angle),math.sin(angle)]
            if c.topology=="radial_spm":
                # Radially textured arc, with the pole sign from the block.
                sign=np.sign(np.cos(angle-self.theta[idx]))
                self.e[idx]=sign[:,None]*self.xy[idx]/self.r[idx,None]
            self.seg[idx]=seg;self.skin[idx]=skin
            rg=c.mag[0 if c.outer else 1]*.001
            self.corner[idx]=np.minimum(np.hypot(self.r[idx]-rg,self.r[idx]*(self.theta[idx]-l)),
                                        np.hypot(self.r[idx]-rg,self.r[idx]*(self.theta[idx]-r)))<=.00025
            self.groups.setdefault((grade,skin),[]).extend(idx)
        self.groups={k:np.array(v) for k,v in self.groups.items()}
        self.V=fem.functionspace(mesh,("Lagrange",2))
        self.A=fem.Function(self.V)
        self.bc=boundary_bc(self.V,[lambda x,rr=rr:np.isclose(np.hypot(x[0],x[1]),rr*.001,atol=1e-9,rtol=0) for rr in c.enclosure],fem.Function(self.V))
        self.mpc=sector_constraint(self.V,math.degrees(c.sector),[self.bc],-1)
        Qe=basix.ufl.quadrature_element(mesh.topology.cell_name(),degree=2)
        Qev=basix.ufl.quadrature_element(mesh.topology.cell_name(),value_shape=(2,),degree=2)
        self.Q=fem.functionspace(mesh,Qe)
        self.Qv=fem.functionspace(mesh,Qev)
        self.ncells=len(names)
        self.nq=len(self.Q.element.interpolation_points())
        assert self.nq==3
        assert self.Q.dofmap.list.shape==(self.ncells,self.nq)
        assert self.Qv.dofmap.list.shape==(self.ncells,self.nq)
        self.q_index=self.Q.dofmap.list.reshape(-1)
        self.qv_index=self.Qv.dofmap.list.reshape(-1)
        points,qw=basix.make_quadrature(basix.CellType.triangle,2)
        assert np.allclose(self.Q.element.interpolation_points(),points)
        assert np.allclose(self.Qv.element.interpolation_points(),points)
        self.qw=qw/qw.sum()
        self.cell_of_q=np.repeat(np.arange(self.ncells),self.nq)
        self.steel_q=self.steel[self.cell_of_q]
        self.mag_q=self.mag[self.cell_of_q]
        self.e_q=self.e[self.cell_of_q]
        self.skin_q=self.skin[self.cell_of_q]
        self.corner_q=self.corner[self.cell_of_q]
        self.seg_q=self.seg[self.cell_of_q]
        self.groups_q={k:(v[:,None]*self.nq+np.arange(self.nq)[None,:]).ravel()
                       for k,v in self.groups.items()}
        self.q_weight=(self.area[:,None]*self.qw[None,:]).ravel()
        self.nu=fem.Function(self.Q)
        self.src=coefficient(mesh,np.zeros(len(names)))
        self.rem=fem.Function(self.Qv)
        assign(self.nu,np.full(len(self.cell_of_q),1/MU0))
        self.dx=ufl.Measure("dx",domain=mesh,metadata={"quadrature_degree":2})
        v=ufl.TestFunction(self.V);u=ufl.TrialFunction(self.V)
        a=self.nu*ufl.inner(ufl.grad(u),ufl.grad(v))*self.dx
        L=(self.src*v+self.rem[0]*v.dx(1)-self.rem[1]*v.dx(0))*self.dx
        self.L=fem.form(L)
        R=self.nu*ufl.inner(ufl.grad(self.A),ufl.grad(v))*self.dx-L
        self.res=fem.form(R)
        # Keep the linear source solve for the manufactured analytic test.
        self.problem=dolfinx_mpc.LinearProblem(a,L,self.mpc,bcs=[self.bc],
                 petsc_options={"ksp_type":"preonly","pc_type":"lu","ksp_error_if_not_converged":True})
        # Full directional differential reluctivity at the same quadrature
        # points as the residual, including the magnet cross derivative.
        self.t00=fem.Function(self.Q)
        self.t01=fem.Function(self.Q)
        self.t10=fem.Function(self.Q)
        self.t11=fem.Function(self.Q)
        Tmat=ufl.as_matrix(((self.t00,self.t01),(self.t10,self.t11)))
        a_jac=ufl.inner(ufl.dot(Tmat,ufl.grad(u)),ufl.grad(v))*self.dx
        self.newton_problem=dolfinx_mpc.LinearProblem(a_jac,-R,self.mpc,bcs=[self.bc],
                 petsc_options={"ksp_type":"preonly","pc_type":"lu","ksp_error_if_not_converged":True})
        self.Bexpr=ufl.as_vector((self.A.dx(1),-self.A.dx(0)))
        self.Bq=fem.Function(self.Qv)
        self.Bq_expr=fem.Expression(self.Bexpr,self.Qv.element.interpolation_points())
        X=ufl.SpatialCoordinate(mesh)
        qcoords=fem.Function(self.Qv)
        qcoords.interpolate(fem.Expression(ufl.as_vector((X[0],X[1])),self.Qv.element.interpolation_points()))
        self.q_xy=qcoords.x.array.reshape(-1,2)[self.qv_index]
        self.max_solve_iterations=0
        self._width_scale=1.0
        self._skin_width_only=False
        self._p_scale=1.0
        self._history_source=None
        self._history_retained={}
        S1=fem.functionspace(mesh,("DG",1,(2,)))
        self.B1=fem.Function(S1)
        self.B1expr=fem.Expression(self.Bexpr,S1.element.interpolation_points())
        self.sample_tree=geometry.bb_tree(mesh,2)
        self.sample_points={}
        x=ufl.SpatialCoordinate(mesh);r=ufl.sqrt(x[0]**2+x[1]**2)
        br=(self.Bexpr[0]*x[0]+self.Bexpr[1]*x[1])/r
        bt=(-self.Bexpr[0]*x[1]+self.Bexpr[1]*x[0])/r
        self.gap_weight=coefficient(mesh,(self.names=="gap").astype(float))
        self.torque_form=fem.form(self.gap_weight*r*br*bt*self.dx)
    def quadrature_field(self):
        self.Bq.interpolate(self.Bq_expr)
        return self.Bq.x.array.reshape(-1,2)[self.qv_index]
    def cell_mean(self,values):
        values=np.asarray(values)
        return np.einsum("cq...,q->c...",values.reshape((self.ncells,self.nq)+values.shape[1:]),self.qw)
    def cell_fields(self):
        B,(_,_,hp,ht,j),_=self.last
        return tuple(self.cell_mean(value) for value in (B,hp,ht,j))
    def currents(self,Ipeak,angle):
        return Ipeak*np.cos(angle-np.arange(3)*2*np.pi/3)
    def winding(self,abc):
        out=np.zeros(len(self.xy)); xy=self.xy[self.coil]
        if self.c.outer: out[self.coil]=gl80_solver.slot_density(xy,np.asarray(abc)*self.c.turns)
        else:
            t=np.arctan2(xy[:,1],xy[:,0]);j=np.floor(t/math.radians(30)+.5).astype(int)
            phase=np.array([0,0,1,1,2,2])[j%6];sign=np.array([1,-1,-1,1,1,-1])[j%6]*(-1.)**(j//6)
            area=.5*(.047**2-.0364**2)*math.radians(15*(1-.45))
            out[self.coil]=np.asarray(abc)[phase]*sign*np.sign(t-j*math.radians(30))*self.c.turns/area
        return out
    def prepare_history(self,history):
        if history is None:return {}
        if history is not self._history_source:
            th,hf,pf=history
            self._history_retained={key:retained_hot(material(*key),(th,hf[idx],pf[idx]))
                                    for key,idx in self.groups_q.items()}
            self._history_source=history
        return self._history_retained

    def state(self,B,T,history=None,prior=None,width_scale=1.0):
        assert width_scale>=1.0 and 0.<=self._p_scale<=1.
        nu=np.full(len(B),1/MU0);rem=np.zeros_like(B)
        hp=np.zeros(len(B));ht=hp.copy();j=hp.copy()
        nu[self.steel_q]=steel_nu(np.linalg.norm(B[self.steel_q],axis=1))
        hot=self.prepare_history(history)
        for (grade,skin),idx in self.groups_q.items():
            m=material(grade,skin);mu=recoil(m,T)
            bp=np.sum(B[idx]*self.e_q[idx],axis=1)
            p=self._p_scale*np.linalg.norm(B[idx]-bp[:,None]*self.e_q[idx],axis=1)/(MU0*mu)
            ws=width_scale if not self._skin_width_only or skin else 1.0
            guess=None if prior is None else prior[idx]
            h,z=invert(m,bp,p,T,guess=guess,retained=hot.get((grade,skin)),width_scale=ws)
            hp[idx],ht[idx],j[idx]=h,p,z
            nu[idx]=1/(MU0*mu);rem[idx]=nu[idx,None]*(bp-MU0*mu*h)[:,None]*self.e_q[idx]
        return nu,rem,hp,ht,j
    def update(self,state):
        assign(self.nu,state[0]);assign(self.rem,state[1])
    def residual(self):
        # MPC assembly projects test functions to independent DOFs.
        def norm(form):
            v=dolfinx_mpc.assemble_vector(form,self.mpc)
            v.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,mode=PETSc.ScatterMode.REVERSE)
            set_bc(v,[self.bc]);n=v.norm();v.destroy();return n
        return norm(self.res)/max(norm(self.L),1e-12)
    def tangent(self,B,state,T,history=None,*,mode="coercive",width_scale=1.0):
        """Quadrature-point 2x2 differential reluctivity in grad(A_z)."""
        assert width_scale>=1.0 and 0.<=self._p_scale<=1.
        nu,_,hp,ht,j=state
        t00=nu.copy();t01=np.zeros(len(B));t10=np.zeros(len(B));t11=nu.copy()
        if mode=="chord":
            assign(self.t00,t00);assign(self.t01,t01)
            assign(self.t10,t10);assign(self.t11,t11)
            return
        if mode not in ("coercive","exact","sym"):
            raise ValueError(f"unknown tangent mode: {mode}")
        mask=self.steel_q
        b=np.linalg.norm(B[mask],axis=1)
        g=np.column_stack((-B[mask,1],B[mask,0]))
        bmax=STEEL["M19"][1][-1]
        nu_d=np.where(b>bmax,1/MU0,steel_nu.derivative(np.minimum(b,bmax)))
        nu_d=np.maximum(nu_d,nu[mask])
        c=(nu_d-nu[mask])/np.maximum(b*b,1e-18)
        t00[mask]+=c*g[:,0]**2
        t01[mask]+=c*g[:,0]*g[:,1]
        t10[mask]+=c*g[:,1]*g[:,0]
        t11[mask]+=c*g[:,1]**2
        hot=self.prepare_history(history)
        for (grade,skin),idx in self.groups_q.items():
            m=material(grade,skin)
            ex,ey=self.e_q[idx].T
            ws=width_scale if not self._skin_width_only or skin else 1.0
            nu_par,dH_dBp=c_tangent(m,hp[idx],ht[idx],j[idx],T,hot.get((grade,skin)),width_scale=ws)
            dH_dBp*=self._p_scale
            if mode=="sym":
                dH_dBp=np.zeros_like(nu_par)
            elif mode=="coercive":
                lim=1.9*np.sqrt(nu_par*nu[idx])
                dH_dBp=np.clip(dH_dBp,-lim,lim)
            eg=-ex*B[idx,1]+ey*B[idx,0]
            sign=np.where(abs(eg)>1e-12,np.sign(eg),0.)
            p0=-ey;p1=ex
            d=nu_par-nu[idx];cross=dH_dBp*sign
            # T = nu_perp I + (nu_par-nu_perp) p p^T
            #              + dH/d|B_perp| * p (sign(e.g) e)^T.
            t00[idx]+=d*p0*p0+cross*p0*ex
            t01[idx]+=d*p0*p1+cross*p0*ey
            t10[idx]+=d*p1*p0+cross*p1*ex
            t11[idx]+=d*p1*p1+cross*p1*ey
        assign(self.t00,t00);assign(self.t01,t01)
        assign(self.t10,t10);assign(self.t11,t11)

    def _width_homotopy(self,T,abc,history,max_iterations,res_tol,*,skin_only=False):
        """Temporary broadening, with adaptive geometric steps to exact ws=1."""
        errors=("Newton line search stalled","nonconvergence","constitutive closure not met")
        loose=max(res_tol,5e-4);steps_done=0;bisections=0
        try:
            self._skin_width_only=bool(skin_only)
            if skin_only and not np.any(self.skin_q):
                raise RuntimeError("nonconvergence: skin-only width continuation has no skin cells")
            starts=(24.,12.) if skin_only else (12.,24.)
            # Retry a smoother starting law only after a convergence failure.
            for ws in starts:
                self.A.x.array[:]=0.;self.A.x.scatter_forward()
                self._width_scale=ws
                try:
                    result=self._solve_once(T,abc,history,min(max_iterations,50),loose)
                    steps_done+=1
                    break
                except RuntimeError as exc:
                    if not str(exc).startswith(errors) or ws==starts[-1]:raise
            ws_curr=ws
            A_saved=self.A.x.array.copy()
            targets=[8.,3.,1.6,1.] if skin_only else [4.,1.8,1.]
            while targets:
                ws_next=targets.pop(0)
                self._width_scale=ws_next
                self.A.x.array[:]=A_saved;self.A.x.scatter_forward()
                try:
                    step_limit=max_iterations if ws_next==1. else min(max_iterations,50)
                    result=self._solve_once(T,abc,history,step_limit,res_tol if ws_next==1. else loose)
                except RuntimeError as exc:
                    self.A.x.array[:]=A_saved;self.A.x.scatter_forward()
                    self._width_scale=ws_curr
                    if (not str(exc).startswith(errors) or bisections>=4
                        or ws_curr/ws_next<1.015):raise
                    targets[0:0]=[math.sqrt(ws_curr*ws_next),ws_next]
                    bisections+=1
                    continue
                ws_curr=ws_next;A_saved=self.A.x.array.copy();steps_done+=1
            assert ws_curr==self._width_scale==1.0 and result["residual"]<res_tol
            return result,steps_done
        finally:
            self._width_scale=1.0
            self._skin_width_only=False

    def _p_scale_homotopy(self,T,abc,history,max_iterations,res_tol):
        """Continue the transverse constitutive argument to its exact value."""
        errors=("Newton line search stalled","nonconvergence","constitutive closure not met")
        loose=max(res_tol,5e-4);steps_done=0;bisections=0
        try:
            self.A.x.array[:]=0.;self.A.x.scatter_forward()
            self._p_scale=0.
            result=self._solve_once(T,abc,history,min(max_iterations,50),loose)
            s_curr=0.;A_saved=self.A.x.array.copy();steps_done=1
            targets=[.5,.85,1.]
            while targets:
                s_next=targets.pop(0)
                self._p_scale=s_next
                self.A.x.array[:]=A_saved;self.A.x.scatter_forward()
                try:
                    step_limit=max_iterations if s_next==1. else min(max_iterations,50)
                    result=self._solve_once(T,abc,history,step_limit,res_tol if s_next==1. else loose)
                except RuntimeError as exc:
                    self.A.x.array[:]=A_saved;self.A.x.scatter_forward()
                    self._p_scale=s_curr
                    if (not str(exc).startswith(errors) or bisections>=4
                        or s_next-s_curr<.02):raise
                    targets[0:0]=[.5*(s_curr+s_next),s_next]
                    bisections+=1
                    continue
                s_curr=s_next;A_saved=self.A.x.array.copy();steps_done+=1
            assert s_curr==self._p_scale==1.0 and result["residual"]<res_tol
            return result,steps_done
        finally:
            self._p_scale=1.0

    def _temperature_homotopy(self,T,abc,max_iterations,res_tol):
        """Exact material at every temperature; no nested width rescue."""
        assert T>20.
        errors=("Newton line search stalled","nonconvergence","constitutive closure not met")
        loose=max(res_tol,5e-4);steps_done=0;bisections=0
        self.A.x.array[:]=0.;self.A.x.scatter_forward()
        result=self._solve_once(20.,abc,None,min(max_iterations,50),loose)
        T_curr=20.;A_saved=self.A.x.array.copy();steps_done=1
        targets=[105.,float(T)] if T>105. else [float(T)]
        while targets:
            T_next=targets.pop(0)
            self.A.x.array[:]=A_saved;self.A.x.scatter_forward()
            try:
                step_limit=max_iterations if T_next==T else min(max_iterations,50)
                result=self._solve_once(T_next,abc,None,step_limit,res_tol if T_next==T else loose)
            except RuntimeError as exc:
                self.A.x.array[:]=A_saved;self.A.x.scatter_forward()
                if (not str(exc).startswith(errors) or bisections>=4
                    or T_next-T_curr<.5):raise
                targets[0:0]=[.5*(T_curr+T_next),T_next]
                bisections+=1
                continue
            T_curr=T_next;A_saved=self.A.x.array.copy();steps_done+=1
        assert T_curr==T and self._width_scale==1.0 and result["residual"]<res_tol
        return result,steps_done,0

    def solve(self,T,abc,history=None,max_iterations=120,res_tol=1e-6):
        assert self._width_scale==1.0 and not self._skin_width_only and self._p_scale==1.0
        self.prepare_history(history)
        warm=bool(np.any(self.A.x.array!=0.))
        cold_restart=False;homotopy_steps=0;width_steps=0;temperature_steps=0;p_scale_steps=0
        continuation_errors=("Newton line search stalled","nonconvergence","constitutive closure not met")
        current=np.asarray(abc)
        try:
            try:
                result=self._solve_once(T,abc,history,max_iterations,res_tol)
            except RuntimeError as exc:
                if not warm or not str(exc).startswith("Newton line search stalled"):raise
                self.A.x.array[:]=0.;self.A.x.scatter_forward()
                cold_restart=True
                cold_limit=min(max_iterations,45) if str(exc).startswith("Newton line search stalled (crawl)") else max_iterations
                result=self._solve_once(T,abc,history,cold_limit,res_tol)
        except RuntimeError as exc:
            if not str(exc).startswith(continuation_errors):raise
            try:
                if np.any(current!=0.):
                    self.A.x.array[:]=0.;self.A.x.scatter_forward()
                    steps=(0.,.5,1.)
                    for frac in steps:
                        step_tol=max(res_tol,5e-4) if frac<1. else res_tol
                        result=self._solve_once(T,frac*current,history,max_iterations,step_tol)
                    homotopy_steps=len(steps)
                else:
                    raise
            except RuntimeError as step_exc:
                if not str(step_exc).startswith(continuation_errors):raise
                try:
                    if np.any(self.skin_q):
                        result,width_steps=self._width_homotopy(T,current,history,max_iterations,res_tol,skin_only=True)
                    else:
                        raise
                except RuntimeError as skin_exc:
                    if not str(skin_exc).startswith(continuation_errors):raise
                    try:
                        result,width_steps=self._width_homotopy(T,current,history,max_iterations,res_tol,skin_only=False)
                    except RuntimeError as width_exc:
                        if not str(width_exc).startswith(continuation_errors):raise
                        try:
                            result,p_scale_steps=self._p_scale_homotopy(T,current,history,max_iterations,res_tol)
                        except RuntimeError as p_exc:
                            if not str(p_exc).startswith(continuation_errors) or T<=20. or history is not None:
                                raise
                            result,temperature_steps,width_steps=self._temperature_homotopy(T,current,max_iterations,res_tol)
        assert (self._width_scale==1.0 and not self._skin_width_only and self._p_scale==1.0
                and result["residual"]<res_tol)
        self.max_solve_iterations=max(self.max_solve_iterations,result["iterations"])
        result["cold_restart"]=cold_restart
        result["homotopy_steps"]=homotopy_steps
        result["p_scale_homotopy_steps"]=p_scale_steps
        result["width_homotopy_steps"]=width_steps
        result["temperature_homotopy_steps"]=temperature_steps
        return result

    def _solve_once(self,T,abc,history,max_iterations,res_tol):
        assign(self.src,self.winding(abc))
        self.A.x.scatter_forward()
        x=self.A.x.array.copy();B=self.quadrature_field()
        old=self.state(B,T,history,width_scale=self._width_scale);self.update(old)
        residual=self.residual()
        hist=[residual]
        db=dj=dn=0.
        kink_jumps=0
        # Search probes may stop earlier; every reported operating point
        # uses the strict default, with exact C constitutive closure in both.
        b_tol,j_tol,nu_tol=(1e-2,1e-2,1e-2) if res_tol>=1e-4 else (1e-4,2e-4,2e-4)
        def try_kink_jump():
            nonlocal x,B,old,residual,db,dj,dn,kink_jumps
            # At a constitutive kink the monotone line search can stall.
            # Permit at most six bounded nonmonotone exact-tangent
            # jumps per attempt; convergence criteria remain unchanged.
            self.A.x.array[:]=x;self.A.x.scatter_forward();self.update(old)
            self.tangent(B,old,T,history,mode="exact",width_scale=self._width_scale)
            dA=self.newton_problem.solve().x.array.copy()
            best=None;best_residual=max(4.0*residual,0.25)
            for alpha in (.5,.25,.125):
                trial=x+alpha*dA
                self.A.x.array[:]=trial;self.A.x.scatter_forward()
                newB=self.quadrature_field()
                try:
                    new=self.state(newB,T,history,old[2],width_scale=self._width_scale)
                except RuntimeError as exc:
                    if str(exc)!="constitutive closure not met":raise
                    continue
                self.update(new)
                new_residual=self.residual()
                if np.isfinite(new_residual) and new_residual<best_residual:
                    best=(trial,newB,new);best_residual=new_residual
                    break
            if best is not None:
                trial,newB,new=best
                db=float(np.max(np.linalg.norm(newB-B,axis=1)))
                dj=float(np.max(abs(new[4]-old[4])))
                dn=float(np.max(abs(np.log(new[0]/old[0]))))
                x,B,old,residual=trial,newB,new,best_residual
                self.A.x.array[:]=x;self.A.x.scatter_forward();self.update(old)
                kink_jumps+=1
                return True
            return False
        for it in range(max_iterations+1):
            if residual<res_tol and db<b_tol and dj<j_tol and dn<nu_tol:
                self.last=(B,old,T)
                return dict(iterations=it,residual=residual,delta_B_T=db,delta_J_T=dj,delta_log_nu=dn,
                            kink_jumps=kink_jumps,**self.metrics())
            if it==max_iterations:break
            accepted=False
            modes=("exact","coercive","sym","chord") if residual<1e-3 else ("coercive","exact","sym","chord")
            for mode in modes:
                if mode!=modes[0]:
                    self.A.x.array[:]=x;self.A.x.scatter_forward();self.update(old)
                self.tangent(B,old,T,history,mode=mode,width_scale=self._width_scale)
                dA=self.newton_problem.solve().x.array.copy()
                alphas=(1.,.5,.25,.125,.0625,.03125,.015625,.0078125) if mode==modes[0] else (1.,.5,.25,.125,.03125)
                for alpha in alphas:
                    trial=x+alpha*dA
                    self.A.x.array[:]=trial;self.A.x.scatter_forward()
                    newB=self.quadrature_field()
                    try:
                        new=self.state(newB,T,history,old[2],width_scale=self._width_scale)
                    except RuntimeError as exc:
                        if str(exc)!="constitutive closure not met":raise
                        continue
                    self.update(new)
                    new_residual=self.residual()
                    if np.isfinite(new_residual) and new_residual<residual:
                        db=float(np.max(np.linalg.norm(newB-B,axis=1)))
                        dj=float(np.max(abs(new[4]-old[4])))
                        dn=float(np.max(abs(np.log(new[0]/old[0]))))
                        x,B,old,residual=trial,newB,new,new_residual
                        accepted=True
                        break
                if accepted:break
            if not accepted and kink_jumps<6:
                accepted=try_kink_jump()
            if not accepted:
                # Restore the accepted state on failure; the reported
                # residual is never a rejected trial or a stale coefficient.
                self.A.x.array[:]=x;self.A.x.scatter_forward();self.update(old)
                raise RuntimeError(f"Newton line search stalled {self.c} T={T} abc={abc}: residual={residual:.3g}, dB={db:.3g}, dJ={dj:.3g}, dlognu={dn:.3g}")
            hist.append(residual)
            if it>=18 and residual>10.0*res_tol and len(hist)>=7 and residual>0.90*hist[-7]:
                if kink_jumps<6 and try_kink_jump():
                    hist=[residual]
                else:
                    self.A.x.array[:]=x;self.A.x.scatter_forward();self.update(old)
                    raise RuntimeError(f"Newton line search stalled (crawl) {self.c} T={T} abc={abc}: residual={residual:.3g}, dB={db:.3g}, dJ={dj:.3g}, dlognu={dn:.3g}")
        raise RuntimeError(f"nonconvergence {self.c} T={T} abc={abc}: residual={residual:.3g}, dB={db:.3g}, dJ={dj:.3g}, dlognu={dn:.3g}")
    def sample(self,r,n=720,full=False,refresh=True):
        key=(r,n)
        if key not in self.sample_points:
            t=np.linspace(-self.c.sector/2,self.c.sector/2,n,endpoint=False)+self.c.sector/(2*n)
            points=np.c_[r*np.cos(t),r*np.sin(t),np.zeros(n)]
            cand=geometry.compute_collisions_points(self.sample_tree,points)
            hit=geometry.compute_colliding_cells(self.mesh,cand,points)
            ids=np.array([hit.links(i)[0] if len(hit.links(i)) else -1 for i in range(n)],np.int32)
            if np.any(ids<0):raise RuntimeError("field sampling outside mesh")
            self.sample_points[key]=(t,points,ids)
        t,points,ids=self.sample_points[key]
        if refresh:self.B1.interpolate(self.B1expr)
        vec=self.B1.eval(points,ids)
        return t,vec if full else np.sum(vec*np.c_[np.cos(t),np.sin(t)],axis=1)
    def metrics(self):
        c=self.c;gi,go=np.array(c.gap)*.001
        torque=(-1 if c.outer else 1)*fem.assemble_scalar(self.torque_form)*c.stack*(2*np.pi/c.sector)/(MU0*(go-gi))
        theta,b=self.sample((gi+go)/2)
        fundamental=2*np.mean(b*np.exp(-1j*c.pp*theta))
        residual_wave=b-np.real(fundamental*np.exp(1j*c.pp*theta))
        thd=100*np.sqrt(2*np.mean(residual_wave**2))/max(abs(fundamental),1e-12)
        leak_r=(c.mag[1]+c.bi_mm+.5 if c.outer else c.mag[0]-c.bi_mm-.5)*.001
        _,leak=self.sample(leak_r,full=True,refresh=False)
        Bmag=np.linalg.norm(self.quadrature_field(),axis=1)
        stator=(self.names=="steel")[self.cell_of_q]
        rq=np.linalg.norm(self.q_xy,axis=1)
        yoke=stator & (rq < .031504 if c.outer else rq > .047)
        tooth=stator & ~yoke
        return dict(T_em_Nm=float(torque),B1_gap_T=float(abs(fundamental)),
                    stator_tooth_B_max_T=float(np.max(Bmag[tooth],initial=0.)),
                    stator_yoke_B_max_T=float(np.max(Bmag[yoke],initial=0.)),
                    B1_phase_rad=float(np.angle(fundamental)),THD_Br_pct=float(thd),
                    B_leak_back_T=float(np.sqrt(np.mean(np.sum(leak**2,axis=1)))))
    def demag(self):
        B,(_,_,hp,ht,j),T=self.last
        opp=np.maximum(-hp,0);psi=np.degrees(np.arctan2(ht,opp))
        margin=np.zeros(len(B));sw=margin.copy()
        for (grade,skin),all_idx in self.groups_q.items():
          for start in range(0,len(all_idx),2048):
            idx=all_idx[start:start+2048]
            m=material(grade,skin)
            # Directional knee at the *same* obliquity, using total reverse field.
            ang=np.radians(psi[idx])
            margin[idx]=(knee_lookup(m,T)(psi[idx])*np.cos(ang)-opp[idx])/1000
            sw[idx]=c_eval(m,hp[idx],ht[idx],T)[1]
        out={}
        zones={"all":self.mag_q,"bulk":self.mag_q&~self.skin_q,"radial":self.mag_q&~self.skin_q&(self.seg_q==0),
               "oblique":self.mag_q&~self.skin_q&(self.seg_q>0),"corner":self.mag_q&self.corner_q,"skin":self.mag_q&self.skin_q}
        for name,mask in zones.items():
            if not mask.any():continue
            m=margin[mask];w=self.q_weight[mask];q1=weighted_quantile(m,w,.01)
            out.update({f"{name}_margin_q01_kAm":q1,f"{name}_margin_q05_kAm":weighted_quantile(m,w,.05),
                        f"{name}_margin_mean_kAm":float(np.average(m,weights=w)),f"{name}_switched_area_pct":float(100*np.average(sw[mask],weights=w)),
                        f"{name}_psi_at_q01_deg":float(psi[mask][np.argmin(abs(m-q1))]),
                        f"{name}_Hopp_q95_kAm":weighted_quantile(opp[mask]/1000,w,.95),
                        f"{name}_Hopp_q99_kAm":weighted_quantile(opp[mask]/1000,w,.99)})
        out["limiting_zone"]=min((k for k in zones if k!="all" and zones[k].any()),key=lambda k:out[f"{k}_margin_q01_kAm"])
        return out,self.cell_mean(margin),self.cell_mean(sw)

def mtpa(engine,T,history=None,peak=2.,hint_angle=None):
    """Two-angle harmonic estimate and verified parabolic local maximum."""
    from scipy.optimize import minimize_scalar
    oc=engine.solve(T,[0.,0.,0.],history)
    engine.mtpa_oc_A=engine.A.x.array.copy()
    reference=oc["B1_phase_rad"]+np.pi/2
    cache={}
    def evaluate(a):
        key=round(float(a)%(2*np.pi),10)
        if key not in cache:
            cache[key]=engine.solve(T,engine.currents(peak,a),history,res_tol=1e-4)["T_em_Nm"]
        return cache[key]
    delta=np.pi/18
    def finish(angle):
        engine.mtpa_torque2=evaluate(angle) if peak==2. else None
        return float(angle),oc
    def local_max(predicted,*,hint=False):
        tc=evaluate(predicted)
        tm=evaluate(predicted-delta);tp=evaluate(predicted+delta)
        denom=tm-2*tc+tp
        if tc>0 and tc>=max(tm,tp) and denom<0:
            angle=predicted+.5*delta*(tm-tp)/denom
            # A previously optimized angle within 0.01 rad of the local
            # parabolic vertex needs no fourth probe.
            if hint and abs(angle-predicted)<=.01:return float(predicted)
            if abs(angle-predicted)<=delta and evaluate(angle)>=max(tm,tp):
                return float(angle)
        return None
    if hint_angle is not None:
        predicted=hint_angle+np.radians(engine.c.pose_deg_e)
        angle=local_max(predicted,hint=True)
        if angle is not None:return finish(angle)
    t0=evaluate(reference);t1=evaluate(reference+np.pi/2)
    predicted=reference+np.arctan2(t1,t0)
    angle=local_max(predicted)
    if angle is not None:return finish(angle)
    # Preserve the global coarse search for non-sinusoidal/saturated cases.
    angles=reference+np.arange(4)*np.pi/2
    coarse=np.array([evaluate(a) for a in angles]);best=angles[int(np.argmax(coarse))]
    opt=minimize_scalar(lambda a:-evaluate(a),bounds=(best-np.pi/2,best+np.pi/2),
                        method="bounded",options={"xatol":.01})
    angle=float(opt.x);torque=-float(opt.fun)
    checks=[evaluate(angle+offset) for offset in (-delta,delta)]
    if torque<=0 or max(checks)>torque*1.005:raise RuntimeError("MTPA angular check failed")
    return finish(angle)

def demagnetizing_angle(engine,T,angle,history=None):
    angles=(angle-np.pi/2,angle+np.pi/2)
    b1_minus,b1_plus=[engine.solve(T,engine.currents(2.,a),history,res_tol=1e-4)["B1_gap_T"] for a in angles]
    assert abs(b1_minus-b1_plus)>1e-4,(engine.c,T,b1_minus,b1_plus)
    return angles[0 if b1_minus<b1_plus else 1]

def matched(engine,T,target,angle,history=None,torque2=None,*,prior_match=None,allow_unattainable=False):
    """Bounded ascending-branch search with strict verification of exports.

    An unavailable target records the best *sampled* converged torque,
    not a certified global physical maximum. The stop reason distinguishes
    sampled rollover/current cap from a high-current solver failure.
    """
    i_cap=45. if engine.c.outer else 100.
    cache={};strict_cache={};best_I=None;best_metrics=None;best_A=None

    class Unavailable(Exception):
        pass

    def remember(i,metrics):
        nonlocal best_I,best_metrics,best_A
        if best_metrics is None or metrics["T_em_Nm"]>best_metrics["T_em_Nm"]:
            best_I=float(i);best_metrics=metrics
            best_A=engine.A.x.array.copy()

    def solve_point(i,*,strict=False,track=True):
        k=float(i)
        try:
            metrics=engine.solve(T,engine.currents(k,angle),history,res_tol=1e-6 if strict else 1e-4)
        except RuntimeError as exc:
            # Do not turn unrelated implementation errors into physics.
            if k>25. and str(exc).startswith(("Newton line search stalled","nonconvergence","constitutive closure not met")):
                raise Unavailable(f"high_current_solver_failure at {k:.2f} A: {exc}") from exc
            raise
        if track:remember(k,metrics)
        return metrics

    def error(i):
        k=float(i)
        if k not in cache:
            cache[k]=solve_point(k)["T_em_Nm"]-target
        return cache[k]

    def successful(peak,result):
        return peak,dict(result,target_attainable=True,
                         max_attainable_torque_Nm=result["T_em_Nm"],
                         I_at_max_torque_peak_A=float(peak),attainability_reason="matched")

    if prior_match is not None and prior_match[0] is not None:
        x0,prev=prior_match
        seed_torque=prev["T_em_Nm"]
        remember(x0,prev)
    else:
        x0=2.
        seed_torque=error(x0)+target if torque2 is None else float(torque2)
    if seed_torque<=0:raise RuntimeError("nonpositive torque predictor")
    seed_I=float(x0)
    f0=seed_torque-target
    cache[seed_I]=f0
    guess=target*x0/seed_torque
    low=min(.7*guess,.7*i_cap)
    high=min(i_cap,1.35*guess)
    if low>=high:raise RuntimeError(f"invalid matched-current bracket for {target} Nm")

    def bracket_root(fn,values):
        lo,hi=low,high
        # Use any already observed ascending sign bracket before probing
        # further up the current curve, where torque may roll over.
        def existing():
            for upper in sorted(k for k,v in values.items() if v>=0.):
                lowers=[k for k,v in values.items() if k<upper and v<=0.]
                if lowers:return max(lowers),upper
            return None
        known=existing()
        if known is None:
            flo=fn(lo)
            if flo>0.:
                hi=lo
                while flo>0. and lo>0.:
                    lo=0. if lo<.05 else .5*lo
                    flo=fn(lo)
                if flo>0.:raise RuntimeError("target below zero-current torque")
            else:
                while True:
                    known=existing()
                    if known is not None:
                        lo,hi=known;break
                    curr=fn(hi)
                    if curr>=0.:break
                    previous=[k for k in values if k<hi]
                    if previous and curr<=values[max(previous)]+1e-3:
                        raise Unavailable("sampled_torque_rollover")
                    if hi>=i_cap:raise Unavailable("current_cap")
                    lo=hi;hi=min(i_cap,hi*1.5)
        else:
            lo,hi=known
        root=brentq(fn,lo,hi,xtol=.005)
        if abs(fn(root))>.005:root=brentq(fn,lo,hi,xtol=.0005)
        return root

    def strict_error(i):
        k=float(i)
        if k not in strict_cache:
            strict_cache[k]=solve_point(k,strict=True)["T_em_Nm"]-target
        return strict_cache[k]

    try:
        x1=float(np.clip(guess,low,high));f1=error(x1)
        peak=None
        for _ in range(5):
            if abs(f1)<=.005:peak=x1;break
            if abs(f0)<=.005:peak=x0;break
            neg=[x for x,f in cache.items() if f<0.]
            pos=[x for x,f in cache.items() if f>0.]
            a=max([low]+[x for x in neg if x<=high])
            b=min([high]+[x for x in pos if x>=low])
            if a>=b or abs(f1-f0)<1e-12:break
            x2=x1-f1*(x1-x0)/(f1-f0)
            if not a<x2<b:
                if neg and pos:x2=.5*(a+b)
                else:break
            if abs(x2-x1)<1e-9:break
            x0,f0=x1,f1;x1=x2;f1=error(x1)
        if peak is None and abs(f1)<=.005:peak=x1
        if peak is None:peak=bracket_root(error,cache)
        # Strict final solve even when the preceding probe used this current.
        result=solve_point(peak,strict=True)
        strict_cache[float(peak)]=result["T_em_Nm"]-target
        if abs(result["T_em_Nm"]-target)>.005:
            peak=bracket_root(strict_error,strict_cache)
            result=solve_point(peak,strict=True)
        if abs(result["T_em_Nm"]-target)>.005:raise RuntimeError("matched torque check")
        return successful(peak,result)
    except Unavailable as exc:
        reason=str(exc)
        # A supplied scalar MTPA predictor is not an exportable field state.
        if best_metrics is None or seed_torque>best_metrics["T_em_Nm"]:
            solve_point(seed_I,strict=True)
        if not allow_unattainable:
            raise RuntimeError(f"matched torque {target} Nm unavailable (max {best_metrics['T_em_Nm']:.3f} Nm at {best_I:.2f} A; {reason})") from exc
        # Restore the best converged field, not a failed high-current trial.
        if best_A is not None:
            engine.A.x.array[:]=best_A;engine.A.x.scatter_forward()
        chosen_I=best_I
        result=engine.solve(T,engine.currents(chosen_I,angle),history,res_tol=1e-6)
        if abs(result["T_em_Nm"]-target)<=.005:
            return successful(chosen_I,result)
        if result["T_em_Nm"]>target:
            # A loose probe can underestimate torque slightly; if the
            # polished point actually brackets the target, solve it.
            strict_cache[chosen_I]=result["T_em_Nm"]-target
            lo=0.
            peak=brentq(strict_error,lo,chosen_I,xtol=.0005)
            result=engine.solve(T,engine.currents(peak,angle),history,res_tol=1e-6)
            if abs(result["T_em_Nm"]-target)>.005:raise RuntimeError("matched torque check")
            return successful(peak,result)
        return None,dict(result,target_attainable=False,
                         max_attainable_torque_Nm=result["T_em_Nm"],
                         I_at_max_torque_peak_A=chosen_I,attainability_reason=reason)

def self_tests():
    """Constitutive and trace tests. Analytic and energy tests are separately
    required before treating the motor sweep as verified."""
    results={}
    rng=np.random.default_rng(20261206)
    for grade in (N49,H,SH,UH,SM):
        for skin in (False,True):
            m=material(grade,skin)
            h=rng.uniform(-2e6,5e5,128);p=rng.uniform(0,1.5e6,h.shape)
            for T in (20.,105.,150.):
                for history in (None,(105.,h*.9,p*.8)):
                    j_ref=np.asarray(python_jlaw(m,h,p,T,history))
                    hot=retained_hot(m,history)
                    jc,_=c_eval(m,h,p,T,hot)
                    parity=float(np.max(abs(jc-j_ref)))
                    b=MU0*h+j_ref
                    hh,jj=invert(m,b,p,T,retained=hot)
                    closure=float(np.max(abs(MU0*hh+jj-b)))
                    direct_error=float(np.max(abs(jj-j_ref)))
                    if parity>=1e-12 or closure>=1e-9 or direct_error>=1e-7:
                        raise AssertionError((grade,skin,T,history is not None,parity,closure,direct_error))
                    results[f"{grade}/{skin}/{T}/{history is not None}"]={
                        "C_vs_Python_J_error_T":parity,"closure_T":closure,"direct_error_T":direct_error}
                angles=rng.uniform(0,90,256)
                knee_error=float(np.max(abs(knee_lookup(m,T)(angles)-direct_knee(m,T,angles))))/1000
                if knee_error>=.5:raise AssertionError((grade,skin,T,"knee interpolation",knee_error))
                results[f"{grade}/{skin}/{T}/knee"]={"knee_error_kAm":knee_error}
    c=Case("gl80_outrunner","radial_spm",1.,1.,seam_mm=0.,skin_mm=0.)
    frame0=next(x for x in gl80_solver.FRAMES if x["sample"]==0)
    frame47=next(x for x in gl80_solver.FRAMES if x["sample"]==47)
    e=Engine(c)
    oc=e.solve(105.,[0.,0.,0.])
    # Neon's frame-convention fit across all eight published frames
    # (R^2=0.99971) identifies a 43.5 deg_e offset between slot_density
    # and the trace sample-0 q-axis pose. Compare peak MTPA at the
    # published current magnitude, not the unshifted abc vector.
    peak0=frame0["phase_peak_current_A"]
    angle0,_=mtpa(e,105.,peak=peak0)
    m0=e.solve(105.,e.currents(peak0,angle0))
    e47=Engine(replace(c,pose_deg_e=frame47["rotor_angle_deg"]*21))
    m47=e47.solve(105.,np.array(frame47["ampere_turns_abc"])/25)
    demag,_,_=e47.demag()
    torque_error=abs(abs(m0["T_em_Nm"])/abs(frame0["torque_Nm"])-1)
    field_error=abs(demag["all_Hopp_q99_kAm"]/frame47["H_reverse_q99_kAm"]-1)
    results["trace"]={"sample0":m0,"sample47":m47,"Hopp_q99_kAm":demag["all_Hopp_q99_kAm"],
                      "torque_relative_error":torque_error,"field_relative_error":field_error,"OC":oc,
                      "sample0_MTPA_angle_rad":angle0,"sample0_peak_A":peak0,
                      "sample0_comparison":"peak_MTPA_at_published_peak_current",
                      "max_nonlinear_iterations":max(e.max_solve_iterations,e47.max_solve_iterations)}
    # Entry 001 is a different reference solver; do not silently accept
    # a discrepancy beyond a declared 15% cross-solver sanity tolerance.
    if (torque_error>.15 or field_error>.15 or abs(oc["T_em_Nm"])>.02
        or not 550<=demag["all_Hopp_q99_kAm"]<=750
        or max(e.max_solve_iterations,e47.max_solve_iterations)>25):
        raise AssertionError(results["trace"])
    results.update(analytic_and_energy_test())
    return results

def analytic_and_energy_test():
    """Independent air-only continuous p=1 Halbach manufactured test.
    Uses P2 Az, anti-periodicity, and the same uniform quadrature scheme.
    The imposed bore current is synthetic, to make virtual work testable
    without invoking a nonconservative nonlinear hysteresis energy.
    """
    # Reuse the polar CAD constructor with an air-only variant, below.
    c=Case("analytic","halbach_2seg",20.,seam_mm=0.,skin_mm=0.)
    e=Engine(c)
    assign(e.nu,np.full(len(e.cell_of_q),1/MU0))
    def solve(angle,current):
        rem=np.zeros_like(e.q_xy)
        theta_q=np.arctan2(e.q_xy[:,1],e.q_xy[:,0])
        phase=2*theta_q[e.mag_q]-angle
        rem[e.mag_q]=np.c_[np.cos(phase),np.sin(phase)]/MU0
        assign(e.rem,rem)
        src=np.where(e.coil,current*np.sin(e.theta),0.)
        assign(e.src,src)
        sol=e.problem.solve();e.A.x.array[:]=sol.x.array;e.A.x.scatter_forward()
        res=e.residual()
        if res>=1e-10:raise AssertionError(res)
        energy=.5*fem.assemble_scalar(fem.form((e.src*e.A+e.rem[0]*e.A.dx(1)-e.rem[1]*e.A.dx(0))*e.dx))*c.stack*2
        return e.metrics(),energy
    oc,_=solve(0.,0.)
    # For ideal mu=1 p=1 cylinder, bore B=Br ln(Rout/Rin), outside B=0.
    analytic=np.log(2.)
    ratio=oc["B_leak_back_T"]/oc["B1_gap_T"]
    error=abs(oc["B1_gap_T"]/analytic-1)
    if ratio>=.15 or error>=.03:raise AssertionError((ratio,error,oc))
    middle,_=solve(.25,2e7)
    d=.001
    _,wp=solve(.25+d,2e7);_,wm=solve(.25-d,2e7)
    fd=(wp-wm)/(2*d)
    rel=abs(middle["T_em_Nm"]-fd)/max(abs(middle["T_em_Nm"]),1e-12)
    if rel>=.02 or abs(oc["T_em_Nm"])>1e-3:raise AssertionError((middle,fd,rel))
    return {"analytic":{"B1_T":oc["B1_gap_T"],"analytic_T":analytic,"relative_error":error,"leak_ratio":ratio},
            "virtual_work":{"T_arkkio_Nm":middle["T_em_Nm"],"T_fd_Nm":fd,"relative_error":rel,"zero_current_T_Nm":oc["T_em_Nm"]}}

if __name__=="__main__":
    import json
    print(json.dumps(self_tests(),indent=2,allow_nan=False))
