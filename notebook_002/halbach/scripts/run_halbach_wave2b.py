"""Full Wave 2B matrix. Outputs are committed only after all solves succeed.
Mechanical results are a declared thin-ring screening prior, not a
qualified interference-fit or composite structural certification.
"""
import csv
import json
import hashlib
import math
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from halbach_fem_core import (Case,Engine,mtpa,matched,self_tests,material,N49,H,SH,UH,SM,
                             gl80_solver,weighted_quantile,MU0,demagnetizing_angle)
from export_wave2c_overrides import (build_wave2c_overrides,validate_overrides,cleanup_wave2c_checkpoints)
import dolfinx
import gmsh
import dolfinx_mpc

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/"data"
CKPT=DATA/"_ckpt"
GL="gl80_outrunner";QD="qdd_inrunner_12s10p"
THICK=(.3,.5,.8)
TOPO=("radial_spm","halbach_2seg","halbach_4seg","bimaterial_2seg")
def matrix():
    out=set()
    for t in (1.,1.5,2.):
        out.add(Case(GL,"radial_spm",t,1.))
        for topo in ("halbach_2seg","halbach_4seg"):
            for bi in (0.,.5):
                out.add(Case(GL,topo,t,bi))
            if topo=="halbach_2seg":
                for alpha in (.4,.6,.7):out.add(Case(GL,topo,t,alpha=alpha))
        for rad,tan in ((N49,SM),(N49,UH),(H,SM),(H,UH)):
            out.add(Case(GL,"bimaterial_2seg",t,radial=rad,tangential=tan))
        out.add(Case(GL,"bimaterial_4seg",t,tangential=SM))
    for t in (2.,3.):
        for sleeve in (0.,.5):out.add(Case(QD,"radial_spm",t,3.5,sleeve))
        for topo in ("halbach_2seg","halbach_4seg"):
            for sleeve in (0.,*THICK):
                out.add(Case(QD,topo,t,sleeve_mm=sleeve))
    for topo in ("halbach_2seg","halbach_4seg"):out.add(Case(QD,topo,5.,sleeve_mm=.5))
    for t in (3.,5.):
        for rad,tan in ((N49,SM),(N49,UH)):
            out.add(Case(QD,"bimaterial_2seg",t,sleeve_mm=.5,radial=rad,tangential=tan))
    for arch,t,sleeve in ((GL,1.5,0.),(QD,3.,.5)):
        for grade in (H,SH,UH,SM):
            for topo in ("radial_spm","halbach_2seg","halbach_4seg"):
                out.add(Case(arch,topo,t,(1. if arch==GL else 3.5) if topo=="radial_spm" else 0.,sleeve,grade,grade))
        for topo in TOPO:
            c=Case(arch,topo,t,(1. if arch==GL else 3.5) if topo=="radial_spm" else 0.,sleeve,tangential=SM if topo.startswith("bimaterial") else N49)
            out.add(c)
            out.add(replace(c,refine=2))
            for seam,skin in ((0.,0.),(.1,0.),(0.,.02)):
                out.add(replace(c,seam_mm=seam,skin_mm=skin))
    # For rotor outer R=43 mm, the requested '43 mm OD' is interpreted
    # as radius (86 mm actual diameter); 43 mm diameter cannot fit stator.
    for topo in ("halbach_2seg","halbach_4seg","bimaterial_2seg","bimaterial_4seg"):
        for sleeve in THICK:
            # Fixed-thickness outer sleeves use the sleeve-free EM rows.
            # Only the distinct fixed-radius magnet thickness needs FEM.
            out.add(Case(GL,topo,round(2.-sleeve,10),sleeve_mm=sleeve,
                         tangential=SM if topo.startswith("bimaterial") else N49,
                         constraint="fixed_outer_radius_43mm"))
    return sorted(out,key=lambda c:tuple(asdict(c).values()))

def cid(c):
    spec=asdict(c)
    # Preserve IDs for all existing primary/ablation cases.
    if spec.get("turns_override") is None:spec.pop("turns_override",None)
    return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]

def masses(e):
    w=e.area*e.c.stack*(2*np.pi/e.c.sector)
    mag=0.;hre=0.;co=0.;moment=0.
    for (grade,skin),idx in e.groups.items():
        mass=float(w[idx].sum()*material(grade,skin).bulk_density_g_cm3*1000)
        mag+=mass
        moment+=float(np.sum(w[idx]*e.r[idx])*material(grade,skin).bulk_density_g_cm3*1000)
        # Scenario fractions, not supplier assays.
        hre+=mass*({SH:.035,UH:.06}.get(grade,0.))
        co+=mass*(.65 if grade==SM else 0.)
    back=float(w[e.names=="back"].sum()*7650)
    glue=float(w[e.names=="adhesive"].sum()*1200) if e.c.topology!="radial_spm" else 0.
    sleeve=float(w[e.names=="sleeve"].sum())
    return dict(magnet_kg=mag,back_kg=back,adhesive_kg=glue,sleeve_m3=sleeve,
                HRE_mass_g=hre*1000,Co_mass_g=co*1000,magnet_mean_radius_m=moment/mag,
                rotor_mass_no_sleeve_kg=mag+back+glue)

def R(c,T):return c.R20*(1+.00393*(T-20))

def rated(e,T,angle,targets,history=None,*,allow_unattainable=False):
    result={};prior=None
    for target in targets:
        prior=matched(e,T,target,angle,history,torque2=e.mtpa_torque2,prior_match=prior,
                      allow_unattainable=allow_unattainable)
        result[target]=prior
    return result

def reference_currents():
    result={}
    for arch,tm,bi,sleeve,target in ((GL,1.,1.,0.,3.),(QD,3.,3.5,.5,8.)):
        e=Engine(Case(arch,"radial_spm",tm,bi,sleeve))
        hint=None
        for T in (105.,150.):
            a,_=mtpa(e,T,hint_angle=hint);hint=a
            for goal,(peak,_) in rated(e,T,a,(2.,3.) if arch==GL else (8.,)).items():
                result[arch,T,goal]=peak
            result[arch,T]=result[arch,T,target]
    return result

def maprows(e,c,T,fault,pose,margin,sw):
    B,hp,ht,j=e.cell_fields()
    out=[]
    for k in np.flatnonzero(e.mag):
        vertices=e.mesh.geometry.x[e.mesh.geometry.dofmap[k],:2]*1000
        polygon={f"v{j}_{axis}_mm":float(vertices[j,i]) for j in range(3) for i,axis in enumerate(("x","y"))}
        out.append(dict(case_id=cid(c),arch=c.arch,topology=c.topology,tm_mm=c.tm_mm,
            radial=c.radial,tangential=c.tangential,T_fault_C=T,fault=fault,pose_deg_e=pose,
            x_mm=float(e.xy[k,0]*1000),y_mm=float(e.xy[k,1]*1000),area_mm2=float(e.area[k]*1e6),
            Bx_T=float(B[k,0]),By_T=float(B[k,1]),Hpar_kAm=float(hp[k]/1000),Hperp_kAm=float(ht[k]/1000),
            Jpar_T=float(j[k]),margin_kAm=float(margin[k]),switched_fraction=float(sw[k]),skin=int(e.skin[k]),
            corner=int(e.corner[k]),segment=int(e.seg[k]),**polygon))
    return out

def primary_case(c):
    """Full pose coverage for nominal primary comparisons, including r=2."""
    if c.constraint!="fixed_thickness" or c.alpha!=.5 or c.seam_mm!=.1 or c.skin_mm!=.02:
        return False
    if c.topology not in (*TOPO,"bimaterial_4seg"):return False
    if c.radial not in (N49,H) or (not c.topology.startswith("bimaterial") and c.radial!=N49):
        return False
    if c.outer:
        return c.tm_mm in (1.,1.5,2.) and c.bi_mm==(1. if c.topology=="radial_spm" else 0.) and c.sleeve_mm==0.
    return c.tm_mm in (2.,3.,5.) and c.sleeve_mm in (0.,.5) and c.bi_mm==(3.5 if c.topology=="radial_spm" else 0.)

def fault_schedule(c):
    """D-axis scan plus the exact Entry 001 sample-47 pose.

    Primary coarse cases scan 0 and 15 electrical degrees. Refined and
    secondary cases use pose zero; GL80 always includes exact sample 47.
    The refined poses are a subset of their coarse counterparts.
    """
    primary=primary_case(c)
    poses=(0.,15.) if primary and c.refine==1 else (0.,)
    schedule={p:["d_axis"] for p in poses}
    if c.outer:
        frame=next(f for f in gl80_solver.FRAMES if f["sample"]==47)
        trace_pose=frame["rotor_angle_deg"]*21
        if "sample47" not in schedule.setdefault(trace_pose,[]):schedule[trace_pose].append("sample47")
    return sorted(schedule.items(),key=lambda item:(item[0]!=0.,item[0]))

def case_run(c,baseline):
    t0=perf_counter()
    print("case",cid(c),c,flush=True)
    engine=Engine(c)
    targets=(2.,3.) if c.outer else (8.,)
    mass=masses(engine)
    case_spec=asdict(c)
    if case_spec.get("turns_override") is None:case_spec.pop("turns_override",None)
    common=dict(case_id=cid(c),**case_spec,**mass,turns=engine.c.turns,R_phase_20C=c.R20,
                g_mech_mm=c.gap[1]-c.gap[0],g_eff_mm=c.gap[1]-c.gap[0]+(0 if c.outer else c.sleeve_mm))
    output=[];maps=[];hot_angles={};hot_oc={}
    for T in (105.,150.):
        angle,oc=mtpa(engine,T,hint_angle=hot_angles.get(105.))
        hot_angles[T]=angle;hot_oc[T]=oc
        A_hot_oc=engine.mtpa_oc_A.copy()
        hot=rated(engine,T,angle,targets,allow_unattainable=True)
        for target,(peak,metrics) in hot.items():
            engine.A.x.array[:]=A_hot_oc;engine.A.x.scatter_forward()
            equal_loss=engine.solve(T,engine.currents(baseline[c.arch,T,target],angle))
            output.append(dict(**common,kind="rated",T_C=T,target_Nm=target,
                         I_rated_peak_A=peak if peak is not None else "unattainable",
                         I_rated_A=peak/math.sqrt(2) if peak is not None else "unattainable",
                         P_cu_rated_W=1.5*peak**2*R(c,T) if peak is not None else "unattainable",
                         equal_loss_torque_Nm=equal_loss["T_em_Nm"],equal_loss_residual=equal_loss["residual"],
                         current_angle_rad=angle,OC_B1_T=oc["B1_gap_T"],OC_THD_pct=oc["THD_Br_pct"],
                         OC_back_leak_T=oc["B_leak_back_T"],**metrics))
    # Pose zero is first. Reuse each pose mesh and its pristine cold
    # solutions at both fault temperatures; do not repeat the same cold MTPA.
    cold_hint=hot_angles[105.]
    for pose,scheduled in fault_schedule(c):
        e=engine if pose==0 else Engine(replace(c,pose_deg_e=pose))
        angle_cold,oc_cold=mtpa(e,20.,hint_angle=cold_hint)
        if pose==0:cold_hint=angle_cold
        # mtpa records the actual OC vector before its angular search.
        A_cold_oc=e.mtpa_oc_A.copy()
        fault_target=3. if c.outer else 8.
        cold=rated(e,20.,angle_cold,(fault_target,))
        A_cold_rated={fault_target:e.A.x.array.copy()}
        for T in (105.,150.):
            faults=[]
            if "d_axis" in scheduled:
                if pose==0:
                    angle_hot,oc_hot=hot_angles[T],hot_oc[T]
                else:
                    angle_hot,oc_hot=mtpa(e,T,hint_angle=hot_angles[T])
                factor=2.5 if c.outer else 3.
                peak=factor*baseline[c.arch,T]
                d_angle=demagnetizing_angle(e,T,angle_hot)
                faults.append(("d_axis",e.currents(peak,d_angle)))
            if "sample47" in scheduled:
                frame=next(f for f in gl80_solver.FRAMES if f["sample"]==47)
                faults.append(("sample47",np.array(frame["ampere_turns_abc"])/25))
            for fault,abc in faults:
                metrics=e.solve(T,abc);demag,margin,sw=e.demag()
                hist=(T,e.last[1][2].copy(),e.last[1][3].copy())
                keymap=(c.refine==1 and c.seam_mm==.1 and c.skin_mm==.02 and c.tm_mm==(1.5 if c.outer else 3.)
                        and c.radial==N49 and c.tangential in (N49,SM) and c.topology in TOPO
                        and c.bi_mm==((1. if c.outer else 3.5) if c.topology=="radial_spm" else 0.)
                        and c.sleeve_mm==(0. if c.outer else .5) and c.alpha==.5)
                if keymap:maps.extend(maprows(e,c,T,fault,pose,margin,sw))
                e.A.x.array[:]=A_cold_oc;e.A.x.scatter_forward()
                ret=e.solve(20.,[0.,0.,0.],hist)
                for target,(cold_peak,cold_metrics) in cold.items():
                    # Restore the pristine same-pose rated field; retain the
                    # exact fault history and fixed pristine operating current.
                    e.A.x.array[:]=A_cold_rated[target];e.A.x.scatter_forward()
                    replay=e.solve(20.,e.currents(cold_peak,angle_cold),hist)
                    output.append(dict(**common,kind="fault",T_C=T,target_Nm=target,fault=fault,
                        fault_pose_deg_e=pose,fault_peak_A=float(np.sqrt(2/3*np.sum(abc**2))),
                        **metrics,**demag,cold_OC_B1_T=oc_cold["B1_gap_T"],return_OC_B1_T=ret["B1_gap_T"],
                        irrev_B1_loss_pct=100*(1-ret["B1_gap_T"]/oc_cold["B1_gap_T"]),
                        irrev_torque_loss_pct=100*(1-replay["T_em_Nm"]/cold_metrics["T_em_Nm"]),
                        return_OC_residual=ret["residual"],return_rated_residual=replay["residual"]))
        if pose!=0:del e
    print(f"DONE {cid(c)} {c.arch} {c.topology} {c.tm_mm:g}mm ({perf_counter()-t0:.1f}s)",flush=True)
    return output,maps

def case_worker(args):
    return case_run(*args)

def annular_stress(a,b,rho,E,poisson,w,p_inside,p_outside=0.):
    """Plane-stress rotating isotropic annulus under radial pressure.
    CFRP uses effective-isotropic hoop properties as an explicitly limited prior.
    """
    k=(3+poisson)*rho*w*w/8
    D=(p_inside-p_outside+k*(b*b-a*a))/(1/a**2-1/b**2)
    A=-p_outside+D/b**2+k*b*b
    r=np.array([a,b])
    sr=A-D/r**2-k*r*r
    st=A+D/r**2-(1+3*poisson)*rho*w*w*r*r/8
    u=r*(st-poisson*sr)/E
    return st,u

def mechanics(rows):
    """Screening at declared interference and material-property priors.
    Fundamental rotor field is synchronous: use measured spatial ripple as
    a conservative proxy for asynchronous sleeve excitation, not B1 at f_e.
    Exact structural stress needs measured interference and laminate layup.
    """
    result=[]
    rated_rows=[r for r in rows if r["kind"]=="rated" and r["refine"]==1]
    mechanical_rows=[]
    for r in rated_rows:
        if (r["arch"]==GL and r["constraint"]=="fixed_thickness" and
                r["sleeve_mm"]==0. and r["tm_mm"] in (1.5,2.) and
                r["topology"]!="radial_spm"):
            # Outer sleeve has the same mu_r as air: same EM case ID and
            # fields, distinct analytical geometry/mass for each sleeve.
            radius=(41.+r["tm_mm"]+r["bi_mm"])*.001
            for thickness in THICK:
                t=thickness*.001
                volume=np.pi*((radius+t)**2-radius**2)*.01
                mechanical_rows.append(dict(r,sleeve_mm=thickness,sleeve_m3=volume))
        elif r["sleeve_mm"] in THICK:
            mechanical_rows.append(r)
    for r in mechanical_rows:
        t=r["sleeve_mm"]*.001
        if t==0:continue
        outer=r["arch"]==GL
        radius=(41+r["tm_mm"]+r["bi_mm"]+r["sleeve_mm"]/2 if outer else 35-r["sleeve_mm"]/2)*.001
        stack=.01 if outer else .04
        reference=next(x for x in rated_rows if x["arch"]==r["arch"] and x["topology"]=="radial_spm"
            and x["tm_mm"]==(1. if outer else 3.) and x["sleeve_mm"]==(0. if outer else .5)
            and x["radial"]==N49 and x["skin_mm"]==.02 and x["seam_mm"]==.1
            and x["target_Nm"]==r["target_Nm"] and x["T_C"]==r["T_C"])
        for label,density,E,strength_Pa,alpha,rho_e in (("CFRP",1580.,140e9,800e6,0.,None),
                                                ("Ti-6Al-4V",4430.,114e9,880e6,8.6e-6,1.71e-6)):
            for rpm in ((8000,12000) if outer else (12000,18000)):
                w=rpm*2*np.pi/60;mag_mass=r["magnet_kg"];sleeve_mass=r["sleeve_m3"]*density
                m=r["rotor_mass_no_sleeve_kg"]+sleeve_mass
                a=radius-t/2;b=radius+t/2
                p_cent=mag_mass*w*w*r["magnet_mean_radius_m"]/(2*np.pi*a*stack)
                p_magnetic=r["OC_B1_T"]**2/(2*MU0) # pressure envelope, not local interblock traction
                # 10 um radial interference, magnet CTE 6 ppm/K, modulus 150 GPa.
                delta=10e-6+radius*(6e-6-alpha)*(r["T_C"]-20)
                poisson=.30 if label=="CFRP" else .34
                _,u_free=annular_stress(a,b,density,E,poisson,w,0.)
                _,u_pressure=annular_stress(a,b,density,E,poisson,0.,1.)
                compliance=float(u_pressure[0])+radius/150e9
                p_fit=max(delta-u_free[0],0)/compliance
                hoop,displacement=annular_stress(a,b,density,E,poisson,w,p_cent+p_magnetic+p_fit)
                stress=float(max(hoop))
                sf=strength_Pa/stress
                # Eddy proxy from ripple, not a time-harmonic solved loss.
                B_ripple=r["OC_B1_T"]*r["OC_THD_pct"]/100
                if outer:B_ripple=min(B_ripple,r["OC_back_leak_T"])
                f=(36 if outer else 12)*rpm/60
                loss=0. if rho_e is None else np.pi**2*f*f*B_ripple**2*t*t/(6*rho_e)*r["sleeve_m3"]
                attainable=r["target_attainable"]
                copper_change=(100*(r["P_cu_rated_W"]/reference["P_cu_rated_W"]-1)
                    if attainable and reference["target_attainable"] else "unattainable")
                # Equal-copper-power torque is calculated by the FEM case replay.
                result.append(dict(case_id=r["case_id"],arch=r["arch"],topology=r["topology"],constraint=r["constraint"],
                     tm_mm=r["tm_mm"],bi_mm=r["bi_mm"],radial=r["radial"],tangential=r["tangential"],alpha=r["alpha"],seam_mm=r["seam_mm"],skin_mm=r["skin_mm"],sleeve_mm=r["sleeve_mm"],sleeve=label,T_C=r["T_C"],rpm=rpm,
                     target_Nm=r["target_Nm"],target_attainable=attainable,
                     max_attainable_torque_Nm=r["max_attainable_torque_Nm"],
                     rotor_mass_g=1000*m,torque_per_rotor_kg=r["target_Nm"]/m if attainable else "unattainable",
                     max_attainable_torque_per_rotor_kg=r["max_attainable_torque_Nm"]/m,
                     hoop_MPa=stress/1e6,radial_growth_um=float(displacement[1])*1e6,SF=sf,SF_ge_2=sf>=2,
                     pressure_centrifugal_MPa=p_cent/1e6,pressure_magnetic_proxy_MPa=p_magnetic/1e6,
                     pressure_fit_MPa=p_fit/1e6,eddy_screen_W=loss,equal_torque_copper_change_pct=copper_change,
                     equal_loss_torque_Nm=r["equal_loss_torque_Nm"]))
    # Minimum safe *sampled* thickness among tested alternatives; no claim of certified threshold.
    def family(x):
        keys=("arch","topology","constraint","bi_mm","sleeve","T_C","rpm",
              "target_Nm","radial","tangential","alpha","seam_mm","skin_mm")
        return tuple(x[k] for k in keys)+(None if x["constraint"]=="fixed_outer_radius_43mm" else x["tm_mm"],)
    safe={}
    for x in result:
        if x["SF_ge_2"]:
            key=family(x);safe[key]=min(safe.get(key,float("inf")),x["sleeve_mm"])
    for x in result:
        x["minimum_safe_sampled_mm"]=safe.get(family(x),"none_in_tested_range")
    return result

def refinement(rows):
    fine=[x for x in rows if x["refine"]==2]
    keys=("arch","topology","tm_mm","bi_mm","sleeve_mm","radial","tangential","alpha","skin_mm","seam_mm",
          "constraint","kind","T_C","target_Nm","fault","fault_pose_deg_e")
    index={tuple(x.get(k) for k in keys):x for x in rows if x["refine"]==1}
    result=[]
    for x in fine:
        y=index[tuple(x.get(k) for k in keys)]
        metrics=("B1_gap_T","T_em_Nm","all_Hopp_q95_kAm","all_Hopp_q99_kAm",
                 "all_margin_q01_kAm","all_switched_area_pct","radial_Hopp_q99_kAm",
                 "oblique_Hopp_q99_kAm","irrev_B1_loss_pct")
        d={k:float(x[k]-y[k]) for k in metrics if k in x and k in y}
        def relative(k):
            return 100*abs(d[k])/max(abs(y[k]),1e-12) if k in d else "not_applicable"
        if x["kind"]=="rated":
            b1=100*abs(x["OC_B1_T"]-y["OC_B1_T"])/max(abs(y["OC_B1_T"]),1e-12)
            tem=100*abs(x["equal_loss_torque_Nm"]-y["equal_loss_torque_Nm"])/max(abs(y["equal_loss_torque_Nm"]),1e-12)
            basis="OC_B1_and_same_baseline_peak_current_torque"
        else:
            b1=relative("B1_gap_T");tem=relative("T_em_Nm")
            basis="fault_B1_and_torque"

        result.append(dict(case_id=x["case_id"],coarse_id=y["case_id"],kind=x["kind"],T_C=x["T_C"],
             target_Nm=x["target_Nm"],fault=x.get("fault","not_applicable"),pose=x.get("fault_pose_deg_e",0),
             absolute_deltas=d,B1_rel_pct=b1,Tem_rel_pct=tem,integral_basis=basis,
             Hopp_q95_rel_pct=relative("all_Hopp_q95_kAm"),
             Hopp_q99_rel_pct=relative("all_Hopp_q99_kAm"),
             irrev_B1_delta_pp=d.get("irrev_B1_loss_pct","not_applicable"),
             integral_gate_pass=(b1<=1. and tem<=2.),
             target_attainable_coarse=y.get("target_attainable","not_applicable"),
             target_attainable_fine=x.get("target_attainable","not_applicable")))
    return result

def save_csv(name,rows):
    if not rows:raise RuntimeError(f"empty {name}")
    fields=sorted(set().union(*(r.keys() for r in rows)))
    for r in rows:
        if any(isinstance(v,(float,np.floating)) and not math.isfinite(v) for v in r.values()):raise RuntimeError("nonfinite value")
        if r.get("kind")=="rated":
            keys=("I_rated_peak_A","I_rated_A","P_cu_rated_W")
            if r["target_attainable"]:
                assert all(not isinstance(r[k],str) for k in keys)
            else:
                assert all(r[k]=="unattainable" for k in keys)
            assert r["residual"]<1e-6
    with (DATA/name).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=fields,restval="not_applicable")
        writer.writeheader();writer.writerows(rows)

def wave2c_factors(rows):
    """Exact exported rated factors plus worst sampled fault by region."""
    rated_rows=[x for x in rows if x["refine"]==1 and x["kind"]=="rated"]
    faults={}
    for x in rows:
        if x["refine"]==1 and x["kind"]=="fault":
            faults.setdefault((x["case_id"],x["T_C"],x["target_Nm"]),[]).append(x)

    def baseline(r,tm,sleeve,bi):
        return next(x for x in rated_rows if x["arch"]==r["arch"]
                    and x["topology"]=="radial_spm" and x["constraint"]=="fixed_thickness"
                    and x["tm_mm"]==tm and x["sleeve_mm"]==sleeve and x["bi_mm"]==bi
                    and x["radial"]==N49 and x["tangential"]==N49 and x["alpha"]==.5
                    and x["skin_mm"]==.02 and x["seam_mm"]==.1
                    and x["target_Nm"]==r["target_Nm"] and x["T_C"]==r["T_C"])

    def region_worst(fs,key,reducer):
        values=[x[key] for x in fs if key in x]
        return float(reducer(values)) if values else "not_applicable"

    def ratio(num,den):
        if isinstance(num,str) or isinstance(den,str) or den<=0:
            return "not_applicable"
        return float(num/den)

    def rated_ratio(r,ref,key):
        if not r["target_attainable"] or not ref["target_attainable"]:
            return "unattainable"
        return float(r[key]/ref[key])

    factors=[]
    identity=("constraint","sleeve_mm","bi_mm","radial","tangential","alpha","seam_mm","skin_mm")
    mass_fields=("rotor_mass_no_sleeve_kg","magnet_kg","back_kg","adhesive_kg","HRE_mass_g","Co_mass_g")
    for r in rated_rows:
        outer=r["arch"]==GL
        ref_r=baseline(r,1. if outer else 3.,0. if outer else .5,1. if outer else 3.5)
        fault_target=3. if outer else 8.
        fs=faults[(r["case_id"],r["T_C"],fault_target)]
        baseline_fs=faults[(ref_r["case_id"],r["T_C"],fault_target)]
        base_hopp=max(x["all_Hopp_q99_kAm"] for x in baseline_fs)
        f=dict(case_id=r["case_id"],baseline_id=ref_r["case_id"],arch=r["arch"],topology=r["topology"],
            tm_mm=r["tm_mm"],T_C=r["T_C"],target_Nm=r["target_Nm"],fault_replay_target_Nm=fault_target,
            B1_factor=r["OC_B1_T"]/ref_r["OC_B1_T"],
            current_factor=rated_ratio(r,ref_r,"I_rated_A"),copper_loss_factor=rated_ratio(r,ref_r,"P_cu_rated_W"),
            target_attainable=r["target_attainable"],max_attainable_torque_Nm=r["max_attainable_torque_Nm"],
            I_at_max_torque_peak_A=r["I_at_max_torque_peak_A"],attainability_reason=r["attainability_reason"],
            worst_bulk_margin_kAm=min(x["bulk_margin_q01_kAm"] for x in fs),
            worst_irrev_B1_loss_pct=max(x["irrev_B1_loss_pct"] for x in fs),
            worst_irrev_torque_loss_pct=max(x["irrev_torque_loss_pct"] for x in fs),
            **{k:r[k] for k in (*identity,*mass_fields)})
        for zone in ("radial","oblique","corner"):
            f[f"worst_{zone}_Hopp_q99_kAm"]=region_worst(fs,f"{zone}_Hopp_q99_kAm",max)
            f[f"worst_{zone}_margin_q01_kAm"]=region_worst(fs,f"{zone}_margin_q01_kAm",min)
        radial=f["worst_radial_Hopp_q99_kAm"]
        oblique=f["worst_oblique_Hopp_q99_kAm"]
        f["baseline_all_Hopp_q99_kAm"]=float(base_hopp)
        f["Hopp_q99_ratio_oblique_to_radial"]=ratio(oblique,radial)
        # Keep both independent regional normalizations, rather than
        # collapsing them to a single demagnetization proxy.
        f["Hopp_q99_ratio_vs_radial_spm_baseline"]={
            "radial":ratio(radial,base_hopp),"oblique":ratio(oblique,base_hopp)}
        if not outer:
            alt=baseline(r,2.,0.,3.5)
            f.update(baseline_2mm_nosleeve_id=alt["case_id"],
                B1_factor_vs_2mm_nosleeve=r["OC_B1_T"]/alt["OC_B1_T"],
                current_factor_vs_2mm_nosleeve=rated_ratio(r,alt,"I_rated_A"),
                copper_loss_factor_vs_2mm_nosleeve=rated_ratio(r,alt,"P_cu_rated_W"))
        # Fail at the case boundary, not after generating a partially
        # populated Wave 2C JSON file.
        json.dumps(f,allow_nan=False)
        factors.append(f)
    return factors

def checkpoint_signature(baseline):
    paths=(Path(__file__),BASE/"scripts/halbach_fem_core.py",BASE/"scripts/export_wave2c_overrides.py",
           BASE/"scripts/wave2b_constitutive.c",BASE/"scripts/wave2b_constitutive.so",
           Path("/shared/track1-smfen/materials_model.py"),Path(gl80_solver.__file__))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    currents={"/".join(map(str,k)):v for k,v in baseline.items()}
    signature=json.dumps({"hashes":hashes,"baseline":currents},sort_keys=True,allow_nan=False)
    return hashlib.sha256(signature.encode()).hexdigest(),hashes

def read_checkpoint(c,code_sig):
    path=CKPT/f"{cid(c)}.json"
    if not path.is_file():return None
    try:
        payload=json.loads(path.read_text())
        if not isinstance(payload,dict) or payload.get("code_sig")!=code_sig:return None
        rows,maps=payload["rows"],payload["maps"]
        if not isinstance(rows,list) or not rows or not isinstance(maps,list):
            raise ValueError("invalid checkpoint shape")
        if any(x["case_id"]!=cid(c) for x in (*rows,*maps)):
            raise ValueError("checkpoint case identity mismatch")
        if any(not 0.<=float(x["residual"])<1e-6 for x in rows):
            raise ValueError("checkpoint residual outside strict tolerance")
        # Reject NaN/Inf and malformed records before reuse.
        json.dumps(payload,allow_nan=False)
        return rows,maps
    except (OSError,ValueError,KeyError,TypeError):
        print(f"Checkpoint invalid, recomputing {cid(c)}",flush=True)
        return None

def write_checkpoint(c,code_sig,rows,maps):
    path=CKPT/f"{cid(c)}.json"
    tmp=CKPT/f"{cid(c)}.json.tmp"
    with tmp.open("w") as f:
        json.dump({"code_sig":code_sig,"rows":rows,"maps":maps},f,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def verify_deliverables(expected_csv_counts,code_sig,factor_count):
    """Read back all five exact outputs before deleting resumable state."""
    for name,count in expected_csv_counts.items():
        with (DATA/name).open() as f:
            reader=csv.DictReader(f)
            if not reader.fieldnames or sum(1 for _ in reader)!=count:
                raise RuntimeError(f"final CSV verification failed: {name}")
    final=json.loads((DATA/"halbach_factors_for_wave2c.json").read_text())
    if final["code_sig"]!=code_sig or len(final["factors"])!=factor_count:
        raise RuntimeError("final Wave 2C JSON verification failed")
    json.dumps(final,allow_nan=False)
    validate_overrides(final["wave2c_fem_overrides"])

def main():
    tests=self_tests()
    print("SELF TESTS PASS",flush=True)
    baseline=reference_currents()
    code_sig,source_hashes=checkpoint_signature(baseline)
    rows=[];maps=[]
    cases=matrix()
    started=perf_counter()
    CKPT.mkdir(parents=True,exist_ok=True)
    pending=[];completed=0
    for c in cases:
        cached=read_checkpoint(c,code_sig)
        if cached is None:
            pending.append(c)
        else:
            r,m=cached;rows.extend(r);maps.extend(m);completed+=1
            print(f"[{completed}/{len(cases)}] cached {c.arch} {c.topology} {c.tm_mm:g} mm {cid(c)}",flush=True)
    if pending:
        pool=ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context("spawn"))
        try:
            futures={pool.submit(case_worker,(c,baseline)):c for c in pending}
            for future in as_completed(futures):
                c=futures[future]
                r,m=future.result()
                write_checkpoint(c,code_sig,r,m)
                rows.extend(r);maps.extend(m);completed+=1
                print(f"[{completed}/{len(cases)}] {c.arch} {c.topology} {c.tm_mm:g} mm {cid(c)} ({perf_counter()-started:.0f}s)",flush=True)
        except BaseException:
            for proc in list((getattr(pool,"_processes",None) or {}).values()):
                if proc.is_alive():
                    proc.terminate()
            pool.shutdown(wait=False,cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    assert completed==len(cases)
    rows.sort(key=lambda r:(r["case_id"],r["kind"],r["T_C"],r["target_Nm"],
                           r.get("fault",""),r.get("fault_pose_deg_e",0.)))
    maps.sort(key=lambda r:(r["case_id"],r["T_fault_C"],r["fault"],r["pose_deg_e"],
                           r["x_mm"],r["y_mm"]))
    mech=mechanics(rows)
    mech.sort(key=lambda r:(r["case_id"],r["T_C"],r["target_Nm"],r["sleeve_mm"],r["sleeve"],r["rpm"]))
    ref=refinement(rows)
    worst=[x for x in ref if not x["integral_gate_pass"]]
    corner_shifts=[x for x in ref if isinstance(x["Hopp_q99_rel_pct"],float) and x["Hopp_q99_rel_pct"]>3.]
    if corner_shifts:print(f"Mesh warning: {len(corner_shifts)} q99 shifts >3%; see JSON",flush=True)
    factors=wave2c_factors(rows)
    overrides=build_wave2c_overrides()
    provenance={"image":"gibbs-science:v1.2","dolfinx":dolfinx.__version__,"gmsh":gmsh.__version__,
      "mpc":getattr(dolfinx_mpc,"__version__","unspecified"),"quadrature_degree":2,"evidence":"modeled prior; not physical measurements",
      "hashes":source_hashes,"code_sig":code_sig,
      "limitations":["degree-2 quadrature-point material coefficients, P2 potential on straight triangles",
      "seam and skin widths nominal at mid-radius; angularly wedged","43 mm interpreted as outer radius, not diameter",
      "sleeve plane-stress annulus with effective isotropic CFRP; magnet compliance, 10 um fit, thermal properties, pressure proxy and eddy losses are unvalidated screening priors",
      "HRE/Co content scenario fractions, not verified chemical assays",
      "equal-loss torque solved at equal copper power only, not total thermal loss",
      "unattainable rows report the best sampled, strictly polished torque; numerical high-current failures are identified separately from sampled rollover or the current cap"],
      "self_tests":tests,"mesh_refinement":ref,"mesh_integral_gate_pass":not worst,"mesh_Hopp_q99_over_3pct_count":len(corner_shifts),
      "matrix_count":len(cases),"process_workers":8,"sweep_elapsed_s":perf_counter()-started,
      "fault_replay_target_Nm":{GL:3.,QD:8.},
      "fault_pose_coverage":{"primary_r1":[0.,15.],"secondary_and_r2":[0.],"GL80_sample47":"additional exact trace pose"},
      "baseline_fault_peak_A":{"/".join(map(str,k)):v for k,v in baseline.items()},"factors":factors,
      "wave2c_fem_overrides":overrides,
      "max_exported_residual":max(float(x["residual"]) for x in rows)}
    deliverables={
        "gl80_halbach_fem.csv":[x for x in rows if x["arch"]==GL],
        "qdd_halbach_fem.csv":[x for x in rows if x["arch"]==QD],
        "retention_sleeve_mechanics.csv":mech,
        "halbach_field_maps.csv":maps}
    for name,records in deliverables.items():save_csv(name,records)
    (DATA/"halbach_factors_for_wave2c.json").write_text(json.dumps(provenance,indent=2,allow_nan=False))
    verify_deliverables({name:len(records) for name,records in deliverables.items()},code_sig,len(factors))
    cleanup_wave2c_checkpoints()
    print("Completed",len(rows),"operating rows",len(maps),"field cells; mesh gate",not worst,flush=True)
    # Keep checkpoints if the scientific verification gate fails; clean
    # only the dedicated checkpoint directory after a verified full run.
    if worst:raise RuntimeError(f"{len(worst)} mesh refinement integral checks exceed B1 1% or torque 2%")
    shutil.rmtree(CKPT)

if __name__=="__main__":main()
