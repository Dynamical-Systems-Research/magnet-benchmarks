"""Track 1 constitutive priors. Fields A/m, polarization T, temperature deg C.

All candidate predictions are rung 3; no aligned coupon measurement is implied.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from scipy.optimize import root, least_squares, brentq
from scipy.special import expit
from magnet_benchmarks.curves import (AlignedCurveModel, MicrostructureState,
    PRESET_MICROSTRUCTURES, compute_curve_metrics, kuzmin_js, angular_switching_factor,
    MU0, KOE_TO_A_M, A_M_TO_KOE)
from viewer_pipeline.materials import n49m_hree_free as native_n49m

EVIDENCE = "rung3_literature_model"
MGOE = 7.957747154594767
P_HA_INTRINSIC = 4.0

class Material:
    evidence = EVIDENCE
    @lru_cache(maxsize=8192)
    def metrics(self, T, obliquity_deg=0):
        a = np.deg2rad(obliquity_deg)
        j0 = float(self.J_descending(0., T))
        if j0 <= 0: return dict(Br_T=j0,Hci_kAm=0.,Hk90_kAm=0.,squareness=0.,BHmax_kJ_m3=0.,BHmax_MGOe=0.,mu_rec=1.)
        def j(h): return float(self.J_descending(-h, T, h*np.tan(a)))
        hi = 5e6
        hk = brentq(lambda h: j(h)-.9*j0, 0, hi)
        hc = brentq(j, 0, hi)
        h = np.linspace(0, hc, 501)
        m = compute_curve_metrics(-h, self.J_descending(-h,T,h*np.tan(a)))
        return dict(Br_T=j0,Hci_kAm=hc/1000,Hk90_kAm=hk/1000,
            squareness=hk/hc,BHmax_kJ_m3=m["bhmax_kJ_m3"],
            BHmax_MGOe=m["bhmax_MGOe"],mu_rec=m["mu_rec_initial"])
    def axial_knee_at_perp_kAm(self,T,H_perp_kAm):
        t,p=np.broadcast_arrays(np.asarray(T,dtype=float),np.asarray(H_perp_kAm,dtype=float))
        if not (np.isfinite(t).all() and np.isfinite(p).all() and (p>=0).all()):
            raise ValueError("finite temperature and finite nonnegative transverse field required")
        lo=np.zeros(t.shape); hi=np.full(t.shape,5e6)
        target=.9*self.J_descending(0,t)
        active=self.J_descending(0,t,p*1000)>target
        j_hi=self.J_descending(-hi,t,p*1000)
        if np.any(active & (~np.isfinite(j_hi) | (j_hi>target))):
            raise ValueError("upper axial field bracket does not reach the 90% J threshold")
        for _ in range(24):
            mid=(lo+hi)/2
            above=self.J_descending(-mid,t,p*1000)>target
            lo=np.where(above,mid,lo); hi=np.where(above,hi,mid)
        return np.where(active,(lo+hi)/2000,0)

@dataclass(eq=False)
class NativeMaterial(Material):
    name: str
    model: AlignedCurveModel
    bulk_density_g_cm3: float
    rho_e_uOhm_m: float=1.45
    def J_descending(self,H_par,T,H_perp=0):
        return self.model.J_descending(H_par,T,H_perp)
    def J_return(self,H_par,T,**kwargs):
        return self.model.J_return(H_par,T,**kwargs)

def normalized_js(T,Tc,s=.55,p=2.5):
    return kuzmin_js(np.asarray(T)+273.15,1.,Tc,s,p)/kuzmin_js(293.15,1.,Tc,s,p)

@dataclass(eq=False)
class LoopModel(Material):
    name: str
    br20: float
    hc20: float # kA/m
    alpha: float # fractional / K
    beta: float # fractional / K
    Tc: float
    bulk_density_g_cm3: float
    rho_e_uOhm_m: float
    sq20: float=.80
    pinning_fraction: float=.75
    mu_rec: float=1.05
    HA_20c_T: float=12.
    hc_cap: float=1e6
    # Logistic switching spread chosen to reproduce axial 20 C knee.
    def br(self,T):
        return self.br20*np.maximum(0.01,1+self.alpha*(np.asarray(T)-20))
    def hc(self,T):
        return np.clip(self.hc20*(1+self.beta*(np.asarray(T)-20)),5,self.hc_cap)*1000
    @lru_cache(maxsize=256)
    def _shape(self):
        b=float(self.br(20)); h=float(self.hc(20)); k=h*self.sq20
        slope=MU0*(self.mu_rec-1)
        pc=(1-slope*h/b)/2
        pk=(.1-slope*k/b)/2
        # Normalize for exact zero-field remanence (negligible initial switching).
        from scipy.special import logit
        if pk<=0:
            k=min(k,.095*b/max(slope,1e-30))
            pk=(.1-slope*k/b)/2
        if not 0 < pk < pc < 1:
            raise ValueError(f"{self.name}: requested knee incompatible with recoil-dominated loop")
        
        width=(h-k)/(logit(pc)-logit(pk))
        center=h-width*logit(pc)
        return center/h,width/h
    def switched(self,H,T,P=0,mult=1.):
        H,P=np.broadcast_arrays(H,P)
        drive=np.hypot(np.maximum(-H,0),P)
        ang=np.arctan2(np.abs(P),np.maximum(-H,0))
        c,w=self._shape(); scale=self.hc(T)*mult
        # Exact axial Hci(T), including the reversible slope, at the clean scale.
        pc=(1-MU0*(self.mu_rec-1)*scale/self.br(T))/2
        if np.any(pc<=0):
            pc=np.maximum(pc,1e-12)  # only used outside attainable coercivity; recoil dominates
        log_e=1/w
        c=w*(log_e+np.log((1-np.exp(-log_e))/pc-1))
        z=(drive/np.maximum(angular_switching_factor(ang,self.pinning_fraction),.25)/scale-c)/w
        z0=-c/w; p0=expit(z0)
        return np.clip((expit(z)-p0)/(1-p0),0,1)
    def anisotropy_T(self,T):
        return self.HA_20c_T*normalized_js(T,self.Tc)**3
    def hard_j(self,H,T,P=0,mult=1.,retained=None):
        frac=self.switched(H,T,P,mult)
        if retained is not None: frac=np.maximum(frac,retained)
        tilt=1/np.sqrt(1+(np.asarray(P)*MU0/self.anisotropy_T(T))**2)
        return self.br(T)*tilt*(1-2*frac)+MU0*(self.mu_rec-1)*np.asarray(H)
    def J_descending(self,H_par,T,H_perp=0):
        return self.hard_j(H_par,T,H_perp)
    def J_return(self,H_par,T,*,excursion_T_C,excursion_H_parallel_A_m,
                 excursion_H_perp_A_m=0,return_H_perp_A_m=0):
        p=self.switched(excursion_H_parallel_A_m,excursion_T_C,excursion_H_perp_A_m)
        return self.hard_j(H_par,T,return_H_perp_A_m,retained=p)

@lru_cache(None)
def smfen_kuzmin_s(alpha_pct):
    # Effective s fit at fixed p=2.5. The empirical s can exceed one;
    # the radicand is positive and decreasing in the 20–200 C model domain.
    return brentq(lambda s:100*(normalized_js(150,746,s)-1)/130-alpha_pct,0,2.5)

@dataclass(eq=False)
class SmFeNModel(Material):
    JS_20C_T=1.54
    TC_K=746.0
    RHO_TD_G_CM3=7.67
    HA_20C_T=14.0
    K1_20C_J_M3=JS_20C_T*HA_20C_T/(2*MU0)
    PINNING_FRACTION=.45
    packing_rel: float=.90
    nonmag_binder_frac: float=.04
    alignment_cos: float=.92
    hci_20c_clean_kAm: float=1050.
    rho_e_uOhm_m: float=3.0
    bulk_density_g_cm3: float|None=None
    alpha_fe_vol_frac: float=0.
    alpha_fe_N_demag: float=.15
    alpha_fe_rem_frac: float=.35
    interface_nucl_gamma: float=2.
    alpha_nucl_mult: float=.55
    binder_density_g_cm3: float=7.14
    void_fill_density_g_cm3: float=0.
    name: str="SmFeN"
    alpha_Br_pct_per_C: float=-.075
    beta_Hci_pct_per_C: float=-.35
    thermal_law: str="kronmuller"
    def __post_init__(self):
        if not (.5<=self.packing_rel<=.98 and .5<=self.alignment_cos<=.98 and 0<=self.alpha_fe_vol_frac<=.15 and 0<=self.nonmag_binder_frac<1):
            raise ValueError("invalid packing, alignment or phase fraction")
        if self.bulk_density_g_cm3 is None:
            self.bulk_density_g_cm3=self.packing_rel*((1-self.nonmag_binder_frac)*7.67+self.nonmag_binder_frac*self.binder_density_g_cm3)+(1-self.packing_rel)*self.void_fill_density_g_cm3
        active=self.packing_rel*(1-self.nonmag_binder_frac)*self.alignment_cos
        self.hard=LoopModel(self.name,1.54*active,
            self.hci_20c_clean_kAm,0,-.0035,746,self.bulk_density_g_cm3,self.rho_e_uOhm_m,.89,.45,1+.05*active/(.90*.96*.92),14.)
        self.kuzmin_s=smfen_kuzmin_s(self.alpha_Br_pct_per_C)
        # P_HA_INTRINSIC=4.0 is a shared phenomenological crystal exponent, unifying HA(T) across tiers rather than a direct single-crystal fit.
        r=float(normalized_js(150,746,self.kuzmin_s))
        r_ha=r**P_HA_INTRINSIC
        h_ratio=1+130*self.beta_Hci_pct_per_C/100
        H20=self.hci_20c_clean_kAm*1000
        self.N_eff=(r_ha-h_ratio)*MU0*H20/(self.JS_20C_T*(r-r_ha))
        self.alpha_micro=(MU0*H20+self.N_eff*self.JS_20C_T)/self.HA_20C_T
        if not (self.N_eff>0 and self.alpha_micro>0):
            raise ValueError("thermal secants imply nonpositive Kronmuller microstructure coefficients")
        self.p_ha_smfen=P_HA_INTRINSIC
        self.hard.br=lambda T:self.hard.br20*normalized_js(T,746,self.kuzmin_s)
        self.hard.hc=self.clean_hci_A_m
        self.hard.anisotropy_T=self.HA_T
    def HA_T(self,T):
        return self.HA_20C_T*normalized_js(T,746,self.kuzmin_s)**P_HA_INTRINSIC
    def clean_hci_A_m(self,T):
        if self.thermal_law=="linear":
            return self.hci_20c_clean_kAm*1000*(1+(np.asarray(T)-20)*self.beta_Hci_pct_per_C/100)
        r=normalized_js(T,746,self.kuzmin_s)
        return (self.alpha_micro*self.HA_20C_T*r**P_HA_INTRINSIC-self.N_eff*self.JS_20C_T*r)/MU0
    def phase_volumes(self):
        """Fixed initial nitride envelope: gas_void is solid volume deficit,
        not thermodynamic N2 gas volume. It is 0.0548*dec, equivalently
        approximately 0.077*alpha_fe_vol_frac (the two bases differ).
        """
        f=self.alpha_fe_vol_frac; dec=f/.7157
        return dict(hard=1-dec,alpha_fe=f,SmN=.2295*dec,gas_void=(1-.7157-.2295)*dec)
    def soft_j(self,H,T):
        """Axial-only reversible Fe shear; no H_perp term or hysteresis memory."""
        js=2.15*normalized_js(T,1043,.5,2.5)
        return np.clip(self.alpha_fe_rem_frac*js+np.asarray(H)*MU0/self.alpha_fe_N_demag,-js,js)
    def _hard_j(self,H,T,P,exc=None):
        f=min(.85,self.interface_nucl_gamma*self.alpha_fe_vol_frac)
        def part(mult):
            retained=None if exc is None else self.hard.switched(*exc,mult)
            return self.hard.hard_j(H,T,P,mult,retained)
        return (1-f)*part(1.)+f*part(self.alpha_nucl_mult)
    def J_descending(self,H_par,T,H_perp=0):
        v=self.phase_volumes()
        return v["hard"]*self._hard_j(H_par,T,H_perp)+self.packing_rel*(1-self.nonmag_binder_frac)*v["alpha_fe"]*self.soft_j(H_par,T)
    def J_return(self,H_par,T,*,excursion_T_C,excursion_H_parallel_A_m,excursion_H_perp_A_m=0,return_H_perp_A_m=0):
        v=self.phase_volumes()
        # Soft Fe sheared loop treated as reversible (no hard-grain memory).
        return v["hard"]*self._hard_j(H_par,T,return_H_perp_A_m,(excursion_H_parallel_A_m,excursion_T_C,excursion_H_perp_A_m))+self.packing_rel*(1-self.nonmag_binder_frac)*v["alpha_fe"]*self.soft_j(H_par,T)

def dy_grade(name,br,hc,k105,k150,alpha,tc):
    base=PRESET_MICROSTRUCTURES["virgin_n48h_gb_engineered"]
    def make(x):
        return NativeMaterial(name,AlignedCurveModel(replace(base,name=name, density_rel=7.55/7.62,
            js_20c_override_T=x[0],alpha_k_base=x[1],alpha_defect_cv=x[2],
            ha_temp_exponent_override=x[3],kuzmin_s=x[4],gb_thermal_softening_per_K=x[5],
            tc_override_K=tc)),7.55,1.50)
    def residual(x):
        m=make(x); a,b,c=[m.metrics(t) for t in (20,105,150)]
        return [(a["Br_T"]-br)/.01,(a["Hci_kAm"]-hc)/10,(a["squareness"]-.925)/.01,
            ((c["Br_T"]/a["Br_T"]-1)/130-alpha)/.00005,
            (b["Hk90_kAm"]-k105)/10,(c["Hk90_kAm"]-k150)/10]
    fit=least_squares(residual,[1.6,.55,.014,3,.7,.0005],
        bounds=([1.3,.25,.0001,.5,0,0],[2.1,1.,.1,8,1.5,.008]),max_nfev=100)
    return make(fit.x)

@lru_cache(None)
def baselines():
    return {
        "N49M_0HRE":NativeMaterial("n49m_hree_free",native_n49m,7.58),
        "N48H_0HRE":NativeMaterial("virgin_n48h_gb_engineered",AlignedCurveModel(PRESET_MICROSTRUCTURES["virgin_n48h_gb_engineered"]),7.57),
        "N48SH_Dy":dy_grade("n48sh_dy",1.39,1590,825,490,-.00115,590),
        "N42UH_Dy":dy_grade("n42uh_dy",1.31,2070,1145,755,-.00110,598),
        # Generic 30–31 MGOe high-Hci class, not VACOMAX 262 HR.
        "Sm2Co17":LoopModel("Sm2Co17_std_114T",1.14,1800,-.00035,-.0025,1093,8.35,.85),
        "Sm2Co17_35e":LoopModel("Sm2Co17_35E",1.19,1800,-.00035,-.0025,1093,8.30,.90)
    }

# Named grade access retains lazy calibration and the original native curve objects.
def __getattr__(name):
    keys={"n49m_hree_free":"N49M_0HRE","virgin_n48h_gb_engineered":"N48H_0HRE",
          "n48sh_dy":"N48SH_Dy","n42uh_dy":"N42UH_Dy","sm2co17_std_114t":"Sm2Co17","sm2co17_35e":"Sm2Co17_35e"}
    if name in keys:return baselines()[keys[name]]
    raise AttributeError(name)

# Explicit illustrative density / resistivity recipes. Packing refers to filled solid
# fraction; a void-filling binder is separate from binder inside that solid.
def smfen_recipe(name,**overrides):
    recipes={
        "polymer_bonded":dict(packing_rel=.65,nonmag_binder_frac=0.,void_fill_density_g_cm3=1.2,rho_e_uOhm_m=180.),
        "warm_compacted_resin":dict(packing_rel=.80,nonmag_binder_frac=0.,void_fill_density_g_cm3=1.2,rho_e_uOhm_m=100.),
        "porous_SPS_80":dict(packing_rel=.80,nonmag_binder_frac=.04,void_fill_density_g_cm3=0.,rho_e_uOhm_m=3.),
        "dense_SPS":dict(packing_rel=.90,nonmag_binder_frac=.04,rho_e_uOhm_m=3.),
        "Zn_bonded":dict(packing_rel=.90,nonmag_binder_frac=.08,binder_density_g_cm3=7.14,rho_e_uOhm_m=2.8),
        "frontier_SPS":dict(packing_rel=.95,nonmag_binder_frac=.03,hci_20c_clean_kAm=1600.,rho_e_uOhm_m=3.),
        "ferrite_coated":dict(packing_rel=.90,nonmag_binder_frac=.04,binder_density_g_cm3=5.,rho_e_uOhm_m=40.)}
    return SmFeNModel(**(recipes["warm_compacted_resin" if name=="warm_compacted" else name]|overrides))
