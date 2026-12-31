"""Focused, strict nonlinear Visual 5 study; run only in gibbs-science:v1.2.

This separate runner never writes the Wave 2C calibration file or its
checkpoints. Current and copper comparisons use grade-matched radial
references, with the same winding, temperature and torque target.
"""
import csv
import hashlib
import json
import math
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import dolfinx
import gmsh
import materials_model
import magnet_benchmarks.curves as benchmark_curves
from viewer_pipeline import firewall
from halbach_fem_core import (Case, Engine, SH, N49, SM, MU0, c_eval, material,
                              mtpa, matched, demagnetizing_angle, gl80_solver, assign)
from run_halbach_wave2b import masses, annular_stress

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/"data"
CKPT=DATA/"_ckpt_v5"
MIRROR=BASE.parent/"visual-bundles"/"visual5_halbach_fem.json"
GL="gl80_outrunner";QD="qdd_inrunner_12s10p"
TEMPS=(105.,150.)
NA="not_applicable"
NO20="not_computed_thick_qdd_use_hot_return"
NO20_SKIN="not_computed_virgin_20c_skin_cliff_use_hot_return"
MESH_ONLY="not_computed_mesh_refinement_check_only"
REPLAY_RESIDUALS=("return_OC_residual","return_rated_residual","cold_return_20C_residual")
BASE_LABELS=("gl80_radial_n48sh","gl80_radial_n49m","qdd_radial_n48sh","qdd_radial_n49m")
CORE_LABELS=(
    "gl80_radial_n48sh","gl80_radial_n49m","gl80_h4_1p5_n48sh","gl80_h4_1p5_n49m",
    "gl80_bimat4_1p5_n48sh","gl80_bimat4_1p5_n49m",
    "qdd_radial_n48sh","qdd_radial_n49m","qdd_h4_6p5_n48sh","qdd_h4_6p5_n49m",
    "qdd_bimat4_6p5_n48sh","qdd_bimat4_6p5_n49m")
# Short JSON keys retain every zoomed magnet cell; geometry is stored once
# per case and aligned by cell index. The CSV uses full names on every row.
CELL_FIELDS={"x":"x_mm","y":"y_mm","r":"r_mm","a":"theta_deg","b":"B_T","j":"J_T",
             "h":"H_par_kAm","p":"H_perp_kAm","o":"H_opp_kAm","m":"margin_kAm",
             "s":"switched_pct","g":"segment","k":"skin","c":"corner"}
GEOMETRY_FIELDS=("x","y","r","a","g","k","c")
DYNAMIC_FIELDS=("b","j","h","p","o","m","s")


def matrix():
    d={}
    def add(label,arch,topology,tm,bi,sleeve,grade,tangent=None,**kw):
        d[label]=Case(arch,topology,tm,bi,sleeve,radial=grade,
                      tangential=grade if tangent is None else tangent,
                      turns_override=25 if arch==GL else 15,**kw)
    for key,grade in (("n48sh",SH),("n49m",N49)):
        add(f"gl80_radial_{key}",GL,"radial_spm",1.,1.,0.,grade)
        add(f"gl80_h4_1p5_{key}",GL,"halbach_4seg",1.5,0.,.5,grade,
            constraint="fixed_outer_radius_43mm")
        add(f"gl80_h4_2p0_{key}",GL,"halbach_4seg",2.,0.,0.,grade)
        add(f"gl80_bimat4_1p5_{key}",GL,"bimaterial_4seg",1.5,0.,.5,grade,SM,
            constraint="fixed_outer_radius_43mm")
        add(f"qdd_radial_{key}",QD,"radial_spm",2.,5.,0.,grade)
        add(f"qdd_h4_6p5_{key}",QD,"halbach_4seg",6.5,0.,.5,grade)
        add(f"qdd_bimat4_6p5_{key}",QD,"bimaterial_4seg",6.5,0.,.5,grade,SM)
    ideal=d["gl80_h4_1p5_n48sh"]
    d["gl80_h4_1p5_ideal"]=replace(ideal,seam_mm=0.,skin_mm=0.)
    d["gl80_h4_1p5_seam_only"]=replace(ideal,skin_mm=0.)
    d["gl80_h4_1p5_n48sh_r2"]=replace(ideal,refine=2)
    for slv,name in ((0.,"00"),(.3,"03"),(.5,"05"),(.8,"08")):
        add(f"qdd_h4_3p0_slv{name}",QD,"halbach_4seg",3.,0.,slv,SH)
    d["qdd_radial_n48sh_r2"]=replace(d["qdd_radial_n48sh"],refine=2)
    d["qdd_h4_3p0_slv05_r2"]=replace(d["qdd_h4_3p0_slv05"],refine=2)
    # Stable explicit order, independent of construction loops.
    order=("gl80_radial_n48sh","gl80_radial_n49m","gl80_h4_1p5_n48sh","gl80_h4_1p5_n49m",
           "gl80_h4_2p0_n48sh","gl80_h4_2p0_n49m","gl80_bimat4_1p5_n48sh","gl80_bimat4_1p5_n49m",
           "gl80_h4_1p5_ideal","gl80_h4_1p5_seam_only","gl80_h4_1p5_n48sh_r2",
           "qdd_radial_n48sh","qdd_radial_n49m","qdd_h4_6p5_n48sh","qdd_h4_6p5_n49m",
           "qdd_bimat4_6p5_n48sh","qdd_bimat4_6p5_n49m","qdd_h4_3p0_slv00","qdd_h4_3p0_slv03",
           "qdd_h4_3p0_slv05","qdd_h4_3p0_slv08","qdd_radial_n48sh_r2","qdd_h4_3p0_slv05_r2")
    assert len(d)==len(set(d.values()))==len(order)==23
    return {label:d[label] for label in order}


def phase_R20(c):
    if c.outer:return float(c.R20)
    # Same slot side area, mean turn length, four series coils per phase,
    # 45% fill and copper resistivity as Case.turns, inverted at exactly 15 turns.
    area=.5*(.047**2-.0364**2)*math.radians(15*(1-.45))
    mean_turn=.08+2*.0417*math.radians(30)
    return float(4*1.72e-8*mean_turn*c.turns**2/(.45*area))


def resistance(c,T):return phase_R20(c)*(1+.00393*(T-20))
def targets(c):return (2.,3.) if c.outer else (6.,)
def mtpa_temp(c):return 150. if not c.outer and c.tm_mm>=5. else 105.
def temp_order(c):return (150.,105.) if mtpa_temp(c)==150. else TEMPS
def ref_label(c):return ("gl80" if c.outer else "qdd")+"_radial_"+("n48sh" if c.radial==SH else "n49m")
def strict(metrics):
    assert 0.<=float(metrics["residual"])<1e-6,metrics
    return metrics


def restore(e,A):
    e.A.x.array[:]=A;e.A.x.scatter_forward()


def matched_targets(e,T,angle,*,torque2=None,allow_unattainable=True):
    result={};prior=None
    for target in targets(e.c):
        peak,metrics=matched(e,T,target,angle,torque2=torque2,prior_match=prior,
                             allow_unattainable=allow_unattainable)
        strict(metrics);result[target]=(peak,metrics)
        prior=(peak,metrics) if peak is not None else None
    return result


class Visual5Engine(Engine):
    continuation_errors=("Newton line search stalled","nonconvergence","constitutive closure not met")

    def _regularized_polish(self,T,abc,history,max_iterations,res_tol):
        """Shift only the Newton matrix; evaluate the original nonlinear residual."""
        assert self._width_scale==1.0 and self._p_scale==1.0
        assign(self.src,self.winding(abc))
        self.A.x.scatter_forward()
        x=self.A.x.array.copy();B=self.quadrature_field()
        prior=self.last[1][2] if hasattr(self,"last") else None
        old=self.state(B,T,history,prior);self.update(old)
        residual=self.residual()
        db=dj=dn=0.;kink_jumps=0
        # Identical tolerances to Engine._solve_once, including search probes.
        b_tol,j_tol,nu_tol=(1e-2,1e-2,1e-2) if res_tol>=1e-4 else (1e-4,2e-4,2e-4)
        shift=0.
        linear_solves=0
        linear_limit=min(80,3*max_iterations)
        for it in range(max_iterations+1):
            if residual<res_tol and db<b_tol and dj<j_tol and dn<nu_tol:
                self.last=(B,old,T)
                return dict(iterations=it,residual=residual,delta_B_T=db,delta_J_T=dj,
                            delta_log_nu=dn,kink_jumps=kink_jumps,**self.metrics())
            if it==max_iterations:break
            accepted=None;best=None;jump=None
            # Try an almost unshifted tangent after a successful regularized step.
            shifts=tuple(dict.fromkeys((shift,0.,.001,.01,.1,1.)))
            restore(self,x);self.update(old)
            self.tangent(B,old,T,history,mode="exact")
            diag0=self.t00.x.array.copy();diag1=self.t11.x.array.copy()
            for lam in shifts:
                if linear_solves>=linear_limit:break
                restore(self,x);self.update(old)
                self.t00.x.array[:]=diag0+lam/MU0
                self.t11.x.array[:]=diag1+lam/MU0
                self.t00.x.scatter_forward();self.t11.x.scatter_forward()
                dA=self.newton_problem.solve().x.array.copy()
                linear_solves+=1
                for alpha in (1.,.5,.25,.125,.0625):
                    trial=x+alpha*dA
                    restore(self,trial)
                    newB=self.quadrature_field()
                    try:
                        new=self.state(newB,T,history,old[2])
                    except RuntimeError as exc:
                        if str(exc)!="constitutive closure not met":raise
                        continue
                    self.update(new);new_residual=self.residual()
                    if not np.isfinite(new_residual):continue
                    dB=float(np.max(np.linalg.norm(newB-B,axis=1)))
                    dJ=float(np.max(abs(new[4]-old[4])))
                    dnu=float(np.max(abs(np.log(new[0]/old[0]))))
                    candidate=(trial,newB,new,new_residual,dB,dJ,dnu,lam)
                    converged=(new_residual<res_tol and dB<b_tol and dJ<j_tol and dnu<nu_tol)
                    if converged or new_residual<.99*residual:
                        accepted=candidate
                        break
                    if new_residual<residual and (best is None or new_residual<best[3]):
                        best=candidate
                    # A bounded half-step may cross a skin switching bend
                    # when small descent steps remain on the stalled branch.
                    if jump is None and alpha==.5 and new_residual<max(4*residual,.25):
                        jump=candidate
                if accepted is not None:break
            if accepted is None:
                if jump is not None and kink_jumps<4:
                    accepted=jump;kink_jumps+=1
                else:
                    accepted=best
            if accepted is None:break
            x,B,old,residual,db,dj,dn,lam=accepted
            restore(self,x);self.update(old)
            shift=lam*.1 if lam>.001 else 0.
        restore(self,x);self.update(old)
        raise RuntimeError(f"nonconvergence: Visual5 regularized polish {self.c} T={T} residual={residual:.3g}")

    def _intermediate_step(self,T,abc,history,ws,max_it,res_tol):
        assert ws>1.0
        assign(self.src,self.winding(abc))
        self.A.x.scatter_forward()
        x=self.A.x.array.copy();B=self.quadrature_field()
        old=self.state(B,T,history,width_scale=ws);self.update(old)
        res=self.residual()
        kink_jumps=0
        for it in range(max_it+1):
            if np.isfinite(res) and res<res_tol:
                self.last=(B,old,T)
                return dict(iterations=it,residual=res)
            if it==max_it:break
            accepted=False
            modes=("exact","coercive","sym","chord") if res<2e-3 else ("coercive","exact","sym","chord")
            for mode in modes:
                restore(self,x);self.update(old)
                self.tangent(B,old,T,history,mode=mode,width_scale=ws)
                dA=self.newton_problem.solve().x.array.copy()
                for alpha in (1.,.5,.25,.125,.0625,.03125,.015625,.0078125):
                    trial=x+alpha*dA
                    restore(self,trial)
                    newB=self.quadrature_field()
                    try:
                        new=self.state(newB,T,history,old[2],width_scale=ws)
                    except RuntimeError as exc:
                        if str(exc)!="constitutive closure not met":raise
                        continue
                    self.update(new)
                    nres=self.residual()
                    if np.isfinite(nres) and nres<res:
                        x,B,old,res=trial,newB,new,nres
                        accepted=True
                        break
                if accepted:break
            if not accepted and kink_jumps<2:
                restore(self,x);self.update(old)
                self.tangent(B,old,T,history,mode="exact",width_scale=ws)
                trial=x+.5*self.newton_problem.solve().x.array.copy()
                restore(self,trial)
                newB=self.quadrature_field()
                try:
                    new=self.state(newB,T,history,old[2],width_scale=ws)
                except RuntimeError as exc:
                    if str(exc)!="constitutive closure not met":raise
                else:
                    self.update(new)
                    nres=self.residual()
                    if np.isfinite(nres) and nres<max(4*res,.25):
                        x,B,old,res=trial,newB,new,nres
                        kink_jumps+=1
                        accepted=True
            if not accepted:
                break
        restore(self,x);self.update(old)
        if np.isfinite(res) and res<5e-4:
            self.last=(B,old,T)
            return dict(iterations=it,residual=res)
        reason="nonconvergence" if it==max_it else "Newton line search stalled"
        raise RuntimeError(f"{reason}: Visual5 intermediate {self.c} T={T} ws={ws:g} residual={res:.3g}")

    def _skin_ladder(self,T,abc,history,max_iterations,res_tol,*,warm=False,starts=None,targets=None):
        step_limit=min(max_iterations,20)
        def step_tol(ws):
            return max(res_tol,1e-5 if ws<=1.1 else 2e-5 if ws<=1.25 else 1e-4 if ws<=1.6 else 2e-4 if ws<=2.5 else 5e-4)
        if starts is None:starts=(2.2,) if warm else (24.,12.)
        targets=([1.4,1.15,1.05,1.] if warm else [10.,4.5,2.2,1.4,1.15,1.05,1.]) if targets is None else list(targets)
        steps_done=0;bisections=0
        try:
            self._skin_width_only=True
            A_seed=self.A.x.array.copy()
            for ws in starts:
                if not warm:
                    self.A.x.array[:]=0.;self.A.x.scatter_forward()
                else:
                    restore(self,A_seed)
                self._width_scale=ws
                try:
                    result=self._intermediate_step(T,abc,history,ws,step_limit,step_tol(ws))
                    steps_done+=1
                    break
                except RuntimeError as exc:
                    if not str(exc).startswith(self.continuation_errors) or ws==starts[-1]:raise
            ws_curr=ws;A_saved=self.A.x.array.copy()
            targets=[t for t in targets if t<ws_curr]
            assert targets and targets[-1]==1.
            while targets:
                ws_next=targets.pop(0)
                self._width_scale=ws_next
                restore(self,A_saved)
                try:
                    if ws_next==1.:
                        try:
                            result=self._solve_once(T,abc,history,min(max_iterations,35),res_tol)
                        except RuntimeError as exc:
                            if not str(exc).startswith(self.continuation_errors):raise
                            result=self._regularized_polish(T,abc,history,min(max_iterations,30),res_tol)
                    else:
                        result=self._intermediate_step(T,abc,history,ws_next,step_limit,step_tol(ws_next))
                except RuntimeError as exc:
                    restore(self,A_saved);self._width_scale=ws_curr
                    if (not str(exc).startswith(self.continuation_errors) or bisections>=4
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

    def _hot_seeded_skin_ladder(self,T,abc,history,max_iterations,res_tol):
        assert T<150. and self._width_scale==1.0 and not self._skin_width_only and self._p_scale==1.0
        self.A.x.array[:]=0.;self.A.x.scatter_forward()
        self._solve_once(150.,abc,None,min(max_iterations,25),max(res_tol,5e-4))
        result,steps_done=self._skin_ladder(T,abc,history,max_iterations,res_tol,
            warm=True,starts=(10.,24.),targets=[10.,4.5,2.2,1.4,1.15,1.05,1.])
        assert (self._width_scale==1.0 and not self._skin_width_only and self._p_scale==1.0
                and result["residual"]<res_tol)
        return result,steps_done

    def solve(self,T,abc,history=None,max_iterations=120,res_tol=1e-6):
        if not (self.c.topology=="halbach_4seg" and self.c.radial==SH
                and self.c.skin_mm>0. and T<=105. and np.any(self.skin_q)):
            return super().solve(T,abc,history,max_iterations=max_iterations,res_tol=res_tol)
        assert self._width_scale==1.0 and not self._skin_width_only and self._p_scale==1.0
        self.prepare_history(history)
        A_init=self.A.x.array.copy()
        width_steps=0;p_scale_steps=0;cold_restart=False
        try:
            result=self._solve_once(T,abc,history,min(max_iterations,15),res_tol)
        except RuntimeError as exc:
            if not str(exc).startswith(self.continuation_errors):raise
            # Core restores the last accepted iterate on a Newton stall.
            try:
                assign(self.src,self.winding(abc))
                B=self.quadrature_field();self.update(self.state(B,T,history))
                if self.residual()>=1e-3:
                    raise RuntimeError("nonconvergence: outside Visual5 polish neighborhood")
                result=self._regularized_polish(T,abc,history,min(max_iterations,15),res_tol)
            except RuntimeError as polish_exc:
                if not str(polish_exc).startswith(self.continuation_errors):raise
                restore(self,A_init)
                try:
                    if not np.any(A_init!=0.):
                        raise RuntimeError("nonconvergence: no warm Visual5 seed")
                    B=self.quadrature_field();self.update(self.state(B,T,history))
                    if self.residual()>=.02:
                        raise RuntimeError("nonconvergence: warm Visual5 seed too far")
                    print(f"Visual5 warm skin continuation {self.c} T={T}",flush=True)
                    result,width_steps=self._skin_ladder(T,abc,history,max_iterations,res_tol,warm=True)
                except RuntimeError as warm_exc:
                    if not str(warm_exc).startswith(self.continuation_errors):raise
                    cold_restart=True
                    try:
                        if T>=150.:raise warm_exc
                        print(f"Visual5 150C-seeded skin continuation {self.c} T={T}",flush=True)
                        result,width_steps=self._hot_seeded_skin_ladder(T,abc,history,max_iterations,res_tol)
                    except RuntimeError as hot_exc:
                        restore(self,A_init)
                        if not str(hot_exc).startswith(self.continuation_errors):raise
                        try:
                            print(f"Visual5 cold skin continuation {self.c} T={T}",flush=True)
                            result,width_steps=self._skin_ladder(T,abc,history,max_iterations,res_tol)
                        except RuntimeError as cold_exc:
                            restore(self,A_init)
                            if not str(cold_exc).startswith(self.continuation_errors):raise
                            try:
                                print(f"Visual5 transverse-field continuation {self.c} T={T}",flush=True)
                                result,p_scale_steps=self._p_scale_homotopy(T,np.asarray(abc),history,min(max_iterations,30),res_tol)
                            except RuntimeError as p_exc:
                                if not str(p_exc).startswith(self.continuation_errors):
                                    restore(self,A_init)
                                    raise
                                try:
                                    assert self._width_scale==1.0 and not self._skin_width_only and self._p_scale==1.0
                                    assign(self.src,self.winding(abc))
                                    self.A.x.scatter_forward()
                                    B=self.quadrature_field()
                                    self.update(self.state(B,T,history,width_scale=1.0))
                                    if not self.residual()<1e-3:raise p_exc
                                    result=self._regularized_polish(T,abc,history,min(max_iterations,30),res_tol)
                                except RuntimeError as final_exc:
                                    restore(self,A_init)
                                    if not str(final_exc).startswith(self.continuation_errors):raise
                                    raise RuntimeError(f"nonconvergence: bounded Visual5 recovery exhausted {self.c} T={T} abc={abc}") from final_exc

        assert (self._width_scale==1.0 and not self._skin_width_only and self._p_scale==1.0
                and result["residual"]<res_tol)
        self.max_solve_iterations=max(self.max_solve_iterations,result["iterations"])
        result.update(cold_restart=cold_restart,homotopy_steps=0,p_scale_homotopy_steps=p_scale_steps,
                      width_homotopy_steps=width_steps,temperature_homotopy_steps=0)
        return result


def reference_worker(label,c):
    e=Visual5Engine(c)
    angle,_=mtpa(e,mtpa_temp(c))
    oc=e.mtpa_oc_A.copy();seed=e.mtpa_torque2
    out={}
    for T in temp_order(c):
        restore(e,oc)
        strict(e.solve(T,[0.,0.,0.]));oc=e.A.x.array.copy()
        rates=matched_targets(e,T,angle,torque2=seed if T==mtpa_temp(c) else None,
                              allow_unattainable=False)
        out[str(int(T))]={str(int(target)):float(peak) for target,(peak,_) in rates.items()}
    return out


def retained_switched_pct(e,history):
    # Engine.demag() uses descending probabilities. For a replay explicitly
    # evaluate the frozen hot-grain history at the returned H and temperature.
    _,(_,_,hp,ht,_),T=e.last
    hot=e.prepare_history(history)
    total=0.;area=0.
    for key,idx in e.groups_q.items():
        _,fs=c_eval(material(*key),hp[idx],ht[idx],T,hot[key])
        w=e.q_weight[idx]
        total+=float(np.dot(w,fs));area+=float(w.sum())
    return 100.*total/area


def snapshot(e,label,T,state,metrics,stats,margin,sw):
    B,(_,_,hp,ht,j),_=e.last
    bc=e.cell_mean(np.linalg.norm(B,axis=1))
    hc=e.cell_mean(hp)/1000;pc=e.cell_mean(ht)/1000
    opp=e.cell_mean(np.maximum(-hp,0.))/1000;jc=e.cell_mean(j)
    theta=np.degrees(e.theta);zoom=10. if e.c.outer else 40.
    indices=np.flatnonzero(e.mag & (abs(theta)<=zoom))
    assert len(indices)>0
    cells=[]
    for k in indices:
        cells.append(dict(x_mm=round(float(e.xy[k,0]*1000),4),y_mm=round(float(e.xy[k,1]*1000),4),
            r_mm=round(float(e.r[k]*1000),4),theta_deg=round(float(theta[k]),4),
            B_T=round(float(bc[k]),4),J_T=round(float(jc[k]),4),
            H_par_kAm=round(float(hc[k]),1),H_perp_kAm=round(float(pc[k]),1),
            H_opp_kAm=round(float(opp[k]),1),margin_kAm=round(float(margin[k]),1),
            switched_pct=round(float(100*sw[k]),1),segment=int(e.seg[k]),
            skin=int(e.skin[k]),corner=int(e.corner[k])))
    c=e.c
    return dict(case_label=label,T_C=T,state=state,cells=cells,
                summary=dict(**metrics,**stats,zoom_cell_count=len(cells),statistics_scope="full_sector_quadrature"),
                rotor_geometry=dict(r_mag_in_mm=c.mag[0],r_mag_out_mm=c.mag[1],
                    r_stator_gap_mm=40.3 if c.outer else 35.6,
                    mechanical_gap_mm=.7 if c.outer else .6,sleeve_mm=c.sleeve_mm,
                    theta_min_deg=-zoom,theta_max_deg=zoom,topology=c.topology,
                    radial_grade=c.radial,tangential_grade=c.tangential))


def ratio_loss(returned,virgin):
    return float(100*(1-returned/virgin)) if virgin>1e-12 else "not_applicable_nonpositive_virgin"


def fault_replay(e,label,common,T,angle,oc,A_oc,virgin20,baseline_peak,eq,A_eq,fault,abc):
    restore(e,A_oc)
    hot=strict(e.solve(T,abc))
    stats,margin,sw=e.demag()
    shot=snapshot(e,label,T,"stall",hot,stats,margin,sw) if label in CORE_LABELS and fault=="d_axis" else None
    _,(_,_,hp,ht,_),_=e.last
    history=(T,hp.copy(),ht.copy());A_fault=e.A.x.array.copy()
    restore(e,A_oc)
    ret=strict(e.solve(T,[0.,0.,0.],history))
    restore(e,A_eq)
    ret_rated=strict(e.solve(T,e.currents(baseline_peak,angle),history))
    restore(e,A_fault)
    cold=strict(e.solve(20.,[0.,0.,0.],history))
    cold_sw=retained_switched_pct(e,history)
    row=dict(**common,kind="fault",T_C=T,target_Nm=max(targets(e.c)),fault=fault,
        fault_pose_deg_e=float(e.c.pose_deg_e),fault_peak_A=float(np.sqrt(2/3*np.sum(np.asarray(abc)**2))),
        **hot,**stats,virgin_hot_B1_T=float(oc["B1_gap_T"]),return_hot_B1_T=float(ret["B1_gap_T"]),
        irrev_B1_loss_pct=ratio_loss(ret["B1_gap_T"],oc["B1_gap_T"]),
        virgin_hot_baseline_current_torque_Nm=float(eq["T_em_Nm"]),
        return_hot_baseline_current_torque_Nm=float(ret_rated["T_em_Nm"]),
        irrev_torque_loss_pct=ratio_loss(ret_rated["T_em_Nm"],eq["T_em_Nm"]),
        return_OC_residual=float(ret["residual"]),return_rated_residual=float(ret_rated["residual"]),
        cold_return_20C_B1_T=float(cold["B1_gap_T"]),cold_return_20C_switched_area_pct=float(cold_sw),
        cold_return_20C_residual=float(cold["residual"]),
        virgin_20C_B1_T=virgin20,
        irrev_B1_loss_20C_pct=ratio_loss(cold["B1_gap_T"],virgin20) if isinstance(virgin20,float) else virgin20)
    return row,shot


MESH_SKIPPED_FIELDS=(
    "I_rated_peak_A","I_rated_A","P_cu_rated_W","target_attainable",
    "I_at_max_torque_peak_A","max_attainable_torque_Nm","attainability_reason",
    "return_hot_B1_T","return_hot_baseline_current_torque_Nm",
    "irrev_B1_loss_pct","irrev_torque_loss_pct","irrev_B1_loss_20C_pct",
    *REPLAY_RESIDUALS,"cold_return_20C_B1_T","cold_return_20C_switched_area_pct",
    "virgin_20C_B1_T")


def case_worker(label,c,baseline,coarse_rows=None):
    start=perf_counter()
    mesh_only=c.refine==2
    assert mesh_only==(coarse_rows is not None)
    if mesh_only:
        coarse_rated={(r["T_C"],r["target_Nm"]):r for r in coarse_rows if r["kind"]=="rated"}
        coarse_fault={(r["T_C"],r["fault"]):r for r in coarse_rows if r["kind"]=="fault"}
    skipped=dict.fromkeys(MESH_SKIPPED_FIELDS,MESH_ONLY)
    e=Visual5Engine(c)
    mass=masses(e)
    # Actual sleeve mass convention in primary comparison is CFRP; Ti is
    # separately evaluated in the retention mechanics table.
    common=dict(case_label=label,case_id=label,**asdict(c),**mass,
                turns=c.turns,R20_ohm=phase_R20(c),
                rotor_mass_g=1000*(mass["rotor_mass_no_sleeve_kg"]+1580*mass["sleeve_m3"]),
                gap_mech_mm=.7 if c.outer else .6,
                gap_effective_mm=.7 if c.outer else .6+c.sleeve_mm)
    out=[];shots=[]
    # The exact trace pose is used in addition to pose zero only for GL80.
    poses=(0.,176.25) if c.outer else (0.,)
    base_angle=None
    for pose in poses:
        eng=e if pose==0. else Visual5Engine(replace(c,pose_deg_e=pose))
        T_mtpa=mtpa_temp(c)
        fault="d_axis" if pose==0. else "sample47"
        if mesh_only:
            A_prev=eng.A.x.array.copy()
        else:
            angle,_=mtpa(eng,T_mtpa,hint_angle=base_angle)
            if pose==0.:base_angle=angle
            seed=eng.mtpa_torque2
            A_prev=eng.mtpa_oc_A.copy()
            if c.topology=="halbach_4seg" and c.radial==SH and c.skin_mm>0.:
                virgin20=NO20_SKIN
            elif c.outer or c.tm_mm<=3.:
                restore(eng,A_prev)
                virgin20=float(strict(eng.solve(20.,[0.,0.,0.]))["B1_gap_T"])
            else:
                virgin20=NO20
        for T in temp_order(c):
            currents=baseline[ref_label(c)][str(int(T))]
            baseline_peak=currents[str(int(max(targets(c))))]
            if mesh_only:
                reference=coarse_fault[(T,fault)]
                angle=reference["current_angle_rad"]
                assert reference["baseline_peak_A"]==baseline_peak
                assert reference["fault_pose_deg_e"]==pose
            restore(eng,A_prev)
            oc=strict(eng.solve(T,[0.,0.,0.]))
            A_oc=eng.A.x.array.copy();A_prev=A_oc
            if pose==0. and label in CORE_LABELS:
                stats,margin,sw=eng.demag()
                shots.append(snapshot(eng,label,T,"oc",oc,stats,margin,sw))
            rates=matched_targets(eng,T,angle,torque2=seed if T==T_mtpa else None) if pose==0. and not mesh_only else {}
            eq_high=A_eq_high=None
            rated_rows=[]
            for target in targets(c) if pose==0. else (max(targets(c)),):
                ref_peak=currents[str(int(target))]
                if mesh_only and pose==0.:
                    coarse_point=coarse_rated[(T,target)]
                    assert coarse_point["current_angle_rad"]==angle
                    assert coarse_point["baseline_peak_A"]==ref_peak
                restore(eng,A_oc)
                eq=strict(eng.solve(T,eng.currents(ref_peak,angle)))
                if target==max(targets(c)):
                    eq_high=eq;A_eq_high=eng.A.x.array.copy()
                if pose==0.:
                    if mesh_only:
                        metrics=dict(eq,**skipped)
                    else:
                        peak,metrics=rates[target]
                        # Three-phase balanced copper loss = 3 I_rms^2 R =
                        # 1.5 I_peak^2 R, not 1.5 I_rms^2 R.
                        metrics=dict(metrics,I_rated_peak_A=peak if peak is not None else "unattainable",
                            I_rated_A=peak/math.sqrt(2) if peak is not None else "unattainable",
                            P_cu_rated_W=1.5*peak**2*resistance(c,T) if peak is not None else "unattainable")
                    rated_rows.append(dict(**common,kind="rated",T_C=T,target_Nm=target,
                        **metrics,R_phase_T_ohm=resistance(c,T),baseline_peak_A=ref_peak,
                        equal_loss_torque_Nm=float(eq["T_em_Nm"]),equal_loss_residual=float(eq["residual"]),
                        current_angle_rad=float(angle),OC_B1_T=float(oc["B1_gap_T"]),OC_residual=float(oc["residual"]),
                        OC_THD_pct=float(oc["THD_Br_pct"]),OC_back_leak_T=float(oc["B_leak_back_T"])))
            if pose==0.:
                if mesh_only:
                    d_angle=reference["d_angle_rad"]
                else:
                    restore(eng,A_oc)
                    d_angle=demagnetizing_angle(eng,T,angle)
                abc=eng.currents(2.5*baseline_peak,d_angle)
            else:
                d_angle=NA
                frame=next(f for f in gl80_solver.FRAMES if f["sample"]==47)
                assert math.isclose(frame["rotor_angle_deg"]*21,pose,abs_tol=1e-6)
                abc=np.asarray(frame["ampere_turns_abc"])/25.
            if mesh_only:
                restore(eng,A_oc)
                hot=strict(eng.solve(T,abc))
                stats,_,_=eng.demag()
                row=dict(**common,kind="fault",T_C=T,target_Nm=max(targets(c)),fault=fault,
                    fault_pose_deg_e=float(pose),fault_peak_A=float(np.sqrt(2/3*np.sum(np.asarray(abc)**2))),
                    **hot,**stats,**skipped,virgin_hot_B1_T=float(oc["B1_gap_T"]),
                    virgin_hot_baseline_current_torque_Nm=float(eq_high["T_em_Nm"]))
                shot=None
                assert row["fault_peak_A"]==reference["fault_peak_A"]
            else:
                row,shot=fault_replay(eng,label,common,T,angle,oc,A_oc,virgin20,baseline_peak,
                                      eq_high,A_eq_high,fault,abc)
            row.update(current_angle_rad=float(angle),d_angle_rad=float(d_angle) if pose==0. else NA,
                       baseline_peak_A=baseline_peak,OC_B1_T=float(oc["B1_gap_T"]),
                       OC_residual=float(oc["residual"]),equal_loss_torque_Nm=float(eq_high["T_em_Nm"]),
                       equal_loss_residual=float(eq_high["residual"]))
            for rated in rated_rows:
                # Replays belong to the d-axis fault at the highest reference
                # target for this case and temperature, shared by rated rows.
                rated.update({k:row[k] for k in REPLAY_RESIDUALS})
                rated["replay_residual_basis"]="highest_target_d_axis_fault" if not mesh_only else MESH_ONLY
            out.extend(rated_rows)
            out.append(row)
            if shot is not None:shots.append(shot)
        if pose!=0.:del eng
    print(f"DONE Visual5 {label} ({perf_counter()-start:.1f}s)",flush=True)
    return out,shots


def mechanics(rows):
    """Same plane-stress annulus screen as Wave 2B, with Visual5 baselines."""
    rated=[r for r in rows if r["kind"]=="rated" and r["refine"]==1]
    refs={(r["case_label"],r["T_C"],r["target_Nm"]):r for r in rated if r["case_label"] in BASE_LABELS}
    out=[]
    for r in rated:
        outer=r["arch"]==GL
        if r["sleeve_mm"]>0.:
            sleeves=(r["sleeve_mm"],)
        elif outer and r["topology"]!="radial_spm" and r["tm_mm"]==2.:
            sleeves=(.3,.5,.8) # external, fixed magnet thickness screening
        else:continue
        ref=refs[(("gl80" if outer else "qdd")+"_radial_"+("n48sh" if r["radial"]==SH else "n49m"),
                  r["T_C"],r["target_Nm"])]
        stack=.01 if outer else .04
        for thickness in sleeves:
            t=thickness*.001
            a=(41+r["tm_mm"]+r["bi_mm"] if outer else 35-thickness)*.001
            b=a+t;radius=(a+b)/2
            volume=math.pi*(b*b-a*a)*stack
            for label,density,E,strength,cte,rho_e,poisson in (
                ("CFRP",1580.,140e9,800e6,0.,None,.30),
                ("Ti-6Al-4V",4430.,114e9,880e6,8.6e-6,1.71e-6,.34)):
                mass=r["rotor_mass_no_sleeve_kg"]+volume*density
                for rpm in ((8000,12000) if outer else (12000,18000)):
                    w=rpm*2*math.pi/60
                    p_cent=r["magnet_kg"]*w*w*r["magnet_mean_radius_m"]/(2*math.pi*a*stack)
                    p_mag=r["OC_B1_T"]**2/(2*MU0)
                    delta=10e-6+radius*(6e-6-cte)*(r["T_C"]-20)
                    _,u_free=annular_stress(a,b,density,E,poisson,w,0.)
                    _,u_pressure=annular_stress(a,b,density,E,poisson,0.,1.)
                    p_fit=max(delta-float(u_free[0]),0.)/(float(u_pressure[0])+radius/150e9)
                    hoop,disp=annular_stress(a,b,density,E,poisson,w,p_cent+p_mag+p_fit)
                    stress=float(max(hoop));sf=strength/stress
                    ripple=r["OC_B1_T"]*r["OC_THD_pct"]/100
                    if outer:ripple=min(ripple,r["OC_back_leak_T"])
                    f=(36 if outer else 12)*rpm/60
                    eddy=0. if rho_e is None else math.pi**2*f*f*ripple**2*t*t/(6*rho_e)*volume
                    change=(100*(r["P_cu_rated_W"]/ref["P_cu_rated_W"]-1)
                            if r["target_attainable"] and ref["target_attainable"] else "unattainable")
                    out.append(dict(case_label=r["case_label"],arch=r["arch"],topology=r["topology"],
                        radial=r["radial"],tangential=r["tangential"],tm_mm=r["tm_mm"],
                        constraint=r["constraint"],sleeve_mm=thickness,sleeve=label,T_C=r["T_C"],
                        target_Nm=r["target_Nm"],rpm=rpm,rotor_mass_g=mass*1000,
                        hoop_MPa=stress/1e6,allowable_MPa=strength/2e6,SF=sf,SF_ge_2=sf>=2,
                        radial_growth_um=float(disp[1])*1e6,eddy_screen_W=eddy,
                        pressure_centrifugal_MPa=p_cent/1e6,pressure_magnetic_proxy_MPa=p_mag/1e6,
                        pressure_fit_MPa=p_fit/1e6,equal_torque_copper_change_pct=change,
                        equal_loss_torque_Nm=r["equal_loss_torque_Nm"]))
    return out


def mesh_verification(rows):
    rated={(r["case_label"],r["T_C"],r["target_Nm"]):r for r in rows if r["kind"]=="rated"}
    fault={(r["case_label"],r["T_C"],r["fault"]):r for r in rows if r["kind"]=="fault"}
    result=[]
    for fine in ("gl80_h4_1p5_n48sh_r2","qdd_radial_n48sh_r2","qdd_h4_3p0_slv05_r2"):
        coarse=fine.removesuffix("_r2")
        for T in TEMPS:
            for target in ((2.,3.) if fine.startswith("gl80") else (6.,)):
                a,b=rated[(coarse,T,target)],rated[(fine,T,target)]
                def rel(x,y):return 100*abs(y-x)/max(abs(x),1e-12)
                b1=rel(a["OC_B1_T"],b["OC_B1_T"]);tor=rel(a["equal_loss_torque_Nm"],b["equal_loss_torque_Nm"])
                for mode in (("d_axis","sample47") if fine.startswith("gl80") else ("d_axis",)):
                    fa,fb=fault[(coarse,T,mode)],fault[(fine,T,mode)]
                    h=rel(fa["all_Hopp_q99_kAm"],fb["all_Hopp_q99_kAm"])
                    result.append(dict(coarse=coarse,fine=fine,T_C=T,target_Nm=target,fault=mode,
                        B1_rel_pct=b1,Tem_rel_pct=tor,Hopp_q99_rel_pct=h,
                        Hopp_q95_rel_pct=rel(fa["all_Hopp_q95_kAm"],fb["all_Hopp_q95_kAm"]),
                        corner_Hopp_q95_rel_pct=rel(fa["corner_Hopp_q95_kAm"],fb["corner_Hopp_q95_kAm"]),
                        corner_Hopp_q99_rel_pct=rel(fa["corner_Hopp_q99_kAm"],fb["corner_Hopp_q99_kAm"]),
                        integral_gate_pass=bool(b1<=1. and tor<=2.),
                        integral_basis="OC fundamental and equal-baseline-current torque"))
    return result


def comparison_table(rows):
    rated=[r for r in rows if r["kind"]=="rated" and r["refine"]==1]
    faults={}
    for r in rows:
        if r["kind"]=="fault":faults.setdefault((r["case_label"],r["T_C"]),[]).append(r)
    fields=("case_label","arch","topology","radial","tangential","tm_mm","bi_mm","sleeve_mm",
            "constraint","seam_mm","skin_mm","T_C","target_Nm","OC_B1_T","I_rated_A","P_cu_rated_W",
            "rotor_mass_g","HRE_mass_g","Co_mass_g","equal_loss_torque_Nm","target_attainable",
            "R20_ohm","gap_effective_mm")
    table=[]
    for r in rated:
        fs=faults[(r["case_label"],r["T_C"])]
        q={k:r[k] for k in fields}
        for zone in ("radial","oblique","corner","skin"):
            for key,fn in (("Hopp_q99_kAm",max),("margin_q01_kAm",min)):
                vals=[f[f"{zone}_{key}"] for f in fs if f"{zone}_{key}" in f]
                q[f"worst_{zone}_{key}"]=float(fn(vals)) if vals else NA
        q["irrev_B1_loss_pct"]=float(max(f["irrev_B1_loss_pct"] for f in fs))
        table.append(q)
    return table


def signature():
    import halbach_fem_core,run_halbach_wave2b
    files=(Path(__file__),Path(halbach_fem_core.__file__),
           Path(run_halbach_wave2b.__file__),BASE/"scripts/wave2b_constitutive.c",
           BASE/"scripts/wave2b_constitutive.so",Path(materials_model.__file__),
           Path(benchmark_curves.__file__),Path(gl80_solver.__file__))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),hashes


def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w") as f:
        json.dump(value,f,allow_nan=False,separators=(",",":"))
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def checkpoint_read(key,sig):
    path=CKPT/(key+".json")
    if not path.is_file():return None
    try:
        data=json.loads(path.read_text())
        if data["signature"]!=sig:return None
        json.dumps(data["result"],allow_nan=False)
        return data["result"]
    except (OSError,ValueError,KeyError,TypeError):
        return None


def checkpoint_write(key,sig,result):
    atomic_json(CKPT/(key+".json"),{"signature":sig,"result":result})


def run_stage(pool,items,submit,sig,prefix):
    result={};pending={}
    for label,c in sorted(items.items(),key=lambda kv: (-getattr(kv[1],"refine",1),-getattr(kv[1],"tm_mm",0.))):
        cached=checkpoint_read(prefix+label,sig)
        if cached is None:pending[submit(label,c)]=label
        else:result[label]=cached
    for future in as_completed(pending):
        label=pending[future];value=future.result()
        checkpoint_write(prefix+label,sig,value);result[label]=value
        print(f"Visual5 {prefix} [{len(result)}/{len(items)}] {label}",flush=True)
    assert len(result)==len(items)
    return result


def write_csv(path,rows):
    assert rows
    fields=sorted(set().union(*(r.keys() for r in rows)))
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,restval=NA)
        writer.writeheader()
        for row in rows:
            json.dumps(row,allow_nan=False);writer.writerow(row)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    with path.open() as f:assert sum(1 for _ in csv.DictReader(f))==len(rows)


def main():
    cases=matrix();sig,hashes=signature();CKPT.mkdir(parents=True,exist_ok=True)
    max_workers=int(os.environ.get("VISUAL5_WORKERS","8"))
    assert 1<=max_workers<=16
    pool=ProcessPoolExecutor(max_workers=max_workers,mp_context=multiprocessing.get_context("spawn"))
    try:
        refs=run_stage(pool,{k:cases[k] for k in BASE_LABELS},lambda k,c:pool.submit(reference_worker,k,c),sig,"ref_")
        case_sig=hashlib.sha256(json.dumps({"code":sig,"references":refs},sort_keys=True,allow_nan=False).encode()).hexdigest()
        coarse_cases={k:c for k,c in cases.items() if c.refine==1}
        fine_cases={k:c for k,c in cases.items() if c.refine==2}
        fine_by_parent={k.removesuffix("_r2"):k for k in fine_cases}
        results={};pending={}

        def queue_case(label,c,job_sig,coarse_rows=None):
            cached=checkpoint_read("case_"+label,job_sig)
            if cached is None:
                pending[pool.submit(case_worker,label,c,refs,coarse_rows)]=(label,job_sig)
            else:
                results[label]=cached

        def queue_fine(parent):
            label=fine_by_parent[parent]
            coarse_rows=results[parent][0]
            fine_sig_k=hashlib.sha256(json.dumps({"case_signature":case_sig,"coarse_rows":coarse_rows},
                                                 sort_keys=True,allow_nan=False).encode()).hexdigest()
            queue_case(label,fine_cases[label],fine_sig_k,coarse_rows)

        for label,c in sorted(coarse_cases.items(),key=lambda kv:(0 if (kv[0]+"_r2") in fine_cases else 1,-kv[1].tm_mm)):
            queue_case(label,c,case_sig)
        for parent in fine_by_parent:
            if parent in results:queue_fine(parent)
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                label,job_sig=pending.pop(future)
                value=future.result()
                checkpoint_write("case_"+label,job_sig,value);results[label]=value
                print(f"Visual5 case_ [{len(results)}/{len(cases)}] {label}",flush=True)
                if label in fine_by_parent:queue_fine(label)
        assert len(results)==23 and set(results)==set(cases)
    except BaseException:
        for proc in list((getattr(pool,"_processes",None) or {}).values()):
            if proc.is_alive():proc.terminate()
        pool.shutdown(wait=False,cancel_futures=True);raise
    else:pool.shutdown(wait=True)
    rows=[];snapshots={};maprows=[];snap_summaries=[];cell_geometry={}
    for label,c in cases.items():
        rr,shots=results[label]
        assert len(rr)==(8 if c.outer else 4) and all(r["case_label"]==label for r in rr)
        rows.extend(rr)
        for shot in shots:
            T=str(int(shot["T_C"]));state=shot["state"]
            snap_summaries.append(dict(case_label=label,T_C=shot["T_C"],state=state,
                **shot["summary"],**shot["rotor_geometry"]))
            for cell in shot["cells"]:
                maprows.append(dict(case_label=label,T_C=shot["T_C"],state=state,**cell))
            geometry=[{short:cell[CELL_FIELDS[short]] for short in GEOMETRY_FIELDS} for cell in shot["cells"]]
            if label in cell_geometry:
                assert cell_geometry[label]==geometry, f"cell ordering changed in {label}"
            else:cell_geometry[label]=geometry
            compact=[{short:cell[CELL_FIELDS[short]] for short in DYNAMIC_FIELDS} for cell in shot["cells"]]
            snapshots.setdefault(label,{}).setdefault(T,{})[state]=dict(
                cells=compact,summary=shot["summary"],rotor_geometry=shot["rotor_geometry"])
    assert set(snapshots)==set(CORE_LABELS)
    assert len(snap_summaries)==48
    assert all(set(temps)=={"105","150"} and all(set(s)=={"oc","stall"} for s in temps.values())
               for temps in snapshots.values())
    max_residual=0.
    for row in rows:
        required=("residual","OC_residual","equal_loss_residual")
        if row["refine"]==1:
            required+=REPLAY_RESIDUALS
        else:
            assert row["refine"]==2
            for k in REPLAY_RESIDUALS:
                assert row[k]==MESH_ONLY,(row["case_label"],k,row[k])
        for k in required:
            assert isinstance(row[k],(int,float)) and 0.<=row[k]<1e-6,(row["case_label"],k,row[k])
            max_residual=max(max_residual,float(row[k]))
    mesh=mesh_verification(rows)
    failures=[r for r in mesh if not r["integral_gate_pass"]]
    if failures:
        print("Visual5 integral mesh gate failed:",json.dumps(failures,allow_nan=False),flush=True)
        raise RuntimeError("Visual5 mesh verification failed; checkpoints preserved")
    mech=mechanics(rows);table=comparison_table(rows)
    ablation_labels=("gl80_h4_1p5_ideal","gl80_h4_1p5_seam_only","gl80_h4_1p5_n48sh")
    datasets={"gl80_halbach_fem.csv":[r for r in rows if r["arch"]==GL],
              "qdd_halbach_fem.csv":[r for r in rows if r["arch"]==QD],
              "retention_sleeve_mechanics.csv":mech,"halbach_field_maps.csv":maprows,
              "halbach_snapshot_summaries.csv":snap_summaries}
    for name,records in datasets.items():write_csv(DATA/name,records)
    for name in datasets:firewall.check_public_bytes((DATA/name).read_bytes())
    source_names=list(datasets)
    if (DATA/"halbach_factors_for_wave2c.json").is_file():
        source_names.append("halbach_factors_for_wave2c.json")
    source_files={f"shared/wave2-halbach-fem/data/{name}":hashlib.sha256((DATA/name).read_bytes()).hexdigest()
                  for name in source_names}
    evidence_basis="2d_nonlinear_dolfinx_fem_modeled_prior"
    caveat=("Modeled 2D nonlinear magnetostatic FEM using Track 1 constitutive curves and effective-isotropic plane-stress retention screening. "
            "Active rotor mass excludes housing, shaft, bearings, and end-windings. "
            "N49M 150 C rows operate 45 C above its 105 C catalog temperature limit. No physical motor or coupon measurement is implied.")
    units={
        "_mm":"mm","_deg":"deg","_deg_e":"deg","_rad":"rad","_T":"T","_kAm":"kA/m",
        "_A":"A","_W":"W","_Nm":"Nm","_g":"g","_kg":"kg","_m3":"m^3","_m":"m",
        "_MPa":"MPa","_um":"um","_pct":"pct","_ohm":"ohm","_rpm":"rpm","_C":"C",
        "current_angle_rad":"rad","d_angle_rad":"rad",
        "case_label":"category","case_id":"category","arch":"category","topology":"category",
        "radial":"category","tangential":"category","constraint":"category","kind":"category",
        "fault":"category","attainability_reason":"category","limiting_zone":"category",
        "replay_residual_basis":"category","state":"category","sleeve":"category",
        "coarse":"category","fine":"category","integral_basis":"text","statistics_scope":"text",
        "radial_grade":"category","tangential_grade":"category",
        "rpm":"rpm","T_C":"C","turns":"count","turns_override":"count","refine":"dimensionless",
        "alpha":"dimensionless","residual":"dimensionless","_residual":"dimensionless",
        "delta_log_nu":"dimensionless","SF":"dimensionless","SF_ge_2":"boolean",
        "target_attainable":"boolean","integral_gate_pass":"boolean","cold_restart":"boolean",
        "iterations":"count","kink_jumps":"count","homotopy_steps":"count",
        "width_homotopy_steps":"count","p_scale_homotopy_steps":"count",
        "temperature_homotopy_steps":"count","case_count":"count","field_snapshot_count":"count",
        "zoom_cell_count":"count","segment":"index","skin":"boolean","corner":"boolean"}
    # The compact cell encoding has explicit per-alias and canonical-name units.
    for short,full in CELL_FIELDS.items():
        unit=units.get(full)
        if unit is None:
            unit=next(value for suffix,value in units.items() if suffix.startswith("_") and full.endswith(suffix))
        units[short]=units[full]=unit
    dataset_metadata={name:{"evidence_basis":evidence_basis,"caveat":caveat+" "+detail}
                      for name,detail in {
        "entry001_closure_table":"Comparison uses matched grade and torque with active rotor mass only.",
        "seam_and_skin_ablation":"Interface penalties compare identical envelope and modeled cut-face damage assumptions.",
        "qdd_inrunner_comparison":"Sleeve gaps and reclaimed-yoke designs are modeled at the specified 15-turn winding.",
        "retention_sleeve_mechanics":"Effective-isotropic hoop stress and interference inputs are screening assumptions, not structural certification.",
        "mesh_refinement_verification":"Integral tolerances apply to open-circuit flux and equal-baseline-current torque; local field quantiles remain diagnostic.",
        "field_snapshots":"Rounded zoomed cell averages accompany full-sector quadrature summaries; stall follows the specified baseline-current fault."}.items()}
    bundle=dict(schema_version="1.0",status="verified_2d_nonlinear_dolfinx",
        evidence_basis=evidence_basis,caveat=caveat,units=units,dataset_metadata=dataset_metadata,
        provenance=dict(source_files=source_files,code_hashes=hashes,code_signature=case_sig,dolfinx=dolfinx.__version__,gmsh=gmsh.__version__,
            case_count=23,field_snapshot_count=48,max_residual=max_residual,baseline="grade-matched radial at same temperature and torque",
            copper_loss="3 I_rms^2 R = 1.5 I_peak^2 R; QDD resistance at 15 turns from winding geometry",
            mass_convention="actual sleeve CFRP in comparison; Ti separate in mechanical screen",
            retention="effective-isotropic plane-stress annulus screening, not structural certification",
            fault_return="same-temperature retained-history losses and 20 C absolute return on all refine 1 cases",
            mesh_refinement_scope="Refine 2 verifies OC B1, equal-baseline-current torque and peak fault overall and corner q95/q99 at matched refine 1 electrical angles. Refine 2 rated rows report equal-baseline-current metrics. Rated-current matching and retained-history replays are skipped.",
            replay_residual_basis="Refine 1 rated rows link replay residuals from the highest-target d-axis fault at the same case and temperature",
            evidence="modeled nonlinear FEM, not physical measurements",
            mesh_gate="OC B1 <= 1%, equal-baseline-current torque <= 2%; local q99 diagnostic only"),
        cell_field_names=CELL_FIELDS,cell_geometry=cell_geometry,
        cell_encoding="Merge cell_geometry[case_label][i] with field_snapshots[case_label][temperature][state].cells[i]; aliases are defined in cell_field_names.",
        entry001_closure_table=[r for r in table if r["arch"]==GL and r["case_label"] not in ablation_labels[:2]],
        seam_and_skin_ablation=[r for r in table if r["case_label"] in ablation_labels],
        qdd_inrunner_comparison=[r for r in table if r["arch"]==QD],
        retention_sleeve_mechanics=mech,mesh_refinement_verification=mesh,field_snapshots=snapshots)
    encoded=json.dumps(bundle,allow_nan=False,separators=(",",":")).encode()
    assert b"/home/" not in encoded and b"Rung" not in encoded and b"$" not in encoded and b"\xe2\x80\x94" not in encoded and b"192.168." not in encoded
    assert b"\\u2014" not in encoded
    firewall.check_public_bytes(encoded)
    print(f"Visual5 bundle size {len(encoded)/1e6:.2f} MB",flush=True)
    # Shared geometry keeps the full cell set compact without thinning.
    # Report the actual size; never discard cells to satisfy a size target.
    atomic_json(DATA/"visual5_halbach_fem.json",bundle)
    atomic_json(MIRROR,bundle)
    assert (DATA/"visual5_halbach_fem.json").read_bytes()==MIRROR.read_bytes()==encoded
    read=json.loads(encoded)
    assert read["status"]=="verified_2d_nonlinear_dolfinx" and len(read["field_snapshots"])==12
    shutil.rmtree(CKPT)
    print(f"Visual5 verified: {len(rows)} operating rows, {len(maprows)} cells, 23 cases",flush=True)

if __name__=="__main__":main()
