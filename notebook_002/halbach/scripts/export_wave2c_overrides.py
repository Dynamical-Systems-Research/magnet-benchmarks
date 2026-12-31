"""Wave 2C geometry-matched FEM calibration cards (separate from 133-case sweep).

Run in gibbs-science:v1.2, with the same compiled constitutive library.
Standalone mode atomically merges the cards into the existing factors JSON
(or creates a cards-only JSON if the main sweep has not yet finalized).
"""
import hashlib
import json
import math
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import materials_model
import magnet_benchmarks.curves as benchmark_curves
from halbach_fem_core import (Case,Engine,mtpa,demagnetizing_angle,material,
                             NativeMaterial,LoopModel,N49,SH,SM,UH,gl80_solver,weighted_quantile)

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/"data"
CKPT=DATA/"_ckpt_w2c"
OUTPUT=DATA/"halbach_factors_for_wave2c.json"
TOPOLOGIES=("halbach_2seg","halbach_4seg","bimaterial_halbach")
MOTORS={
    "drone_gl80_36s42p":("gl80_outrunner",25),
    "qdd_12s10p_sealed":("qdd_inrunner_12s10p",15)}
GRADES={"n48sh_dy":SH,"n49m_0hre":N49,"sm2co17_35e":SM,"n42uh_dy":UH}
TEMPS=(105.,150.)
LEAF_KEYS={"ref_temp_C","reference_geometry","b1_ratio_vs_matched_radial",
           "oc_b1_T","ref_radial_oc_b1_T","radial_block","tangential_block",
           "max_residual","probe_switched_area_delta_pct"}
GEOMETRY_KEYS={"magnet_mm","back_iron_mm","halbach_tm_mm","halbach_back_iron_mm",
               "radial_sleeve_mm","halbach_sleeve_mm","outer_sleeve_mm","turns",
               "radial_block_fraction","tangential_block_fraction","reference_grade",
               "tangential_grade","r_rotor_gap_mm","r_stator_gap_mm","air_gap_mm"}
BLOCK_KEYS={"h_self_ref_kAm","h_self_q95_kAm","ref_br_T","probe_I_peak_A",
            "h_arm_slope_kAm_per_Aturn","h_arm_slope_kAm_per_A"}

def ref_case(motor,grade):
    arch,turns=MOTORS[motor];outer=arch=="gl80_outrunner";g=GRADES[grade]
    return Case(arch,"radial_spm",1. if outer else 2.,1. if outer else 5.,
                sleeve_mm=0.,radial=g,tangential=g,alpha=.5,seam_mm=.1,
                skin_mm=.02,turns_override=turns)

def hal_case(topology,motor,grade):
    arch,turns=MOTORS[motor];outer=arch=="gl80_outrunner";g=GRADES[grade]
    if topology=="halbach_2seg":
        return Case(arch,topology,1. if outer else 2.,1. if outer else 5.,
                    sleeve_mm=0.,radial=g,tangential=g,alpha=.5,seam_mm=.1,
                    skin_mm=.02,turns_override=turns)
    assert topology in TOPOLOGIES
    actual="bimaterial_4seg" if topology=="bimaterial_halbach" else topology
    return Case(arch,actual,1.5 if outer else 6.5,0.,
                sleeve_mm=.5,radial=g,tangential=SM if topology.startswith("bimaterial") else g,
                alpha=.5,seam_mm=.1,skin_mm=.02,turns_override=turns)

def geometry(topology,motor,grade):
    ref=ref_case(motor,grade);hal=hal_case(topology,motor,grade)
    four=topology in ("halbach_4seg","bimaterial_halbach")
    rad_frac=.25 if four else .5
    return {
        "magnet_mm":float(ref.tm_mm),"back_iron_mm":float(ref.bi_mm),
        "halbach_tm_mm":float(hal.tm_mm),"halbach_back_iron_mm":float(hal.bi_mm),
        "radial_sleeve_mm":0.,
        "halbach_sleeve_mm":0. if hal.outer else float(hal.sleeve_mm),
        "outer_sleeve_mm":float(hal.sleeve_mm) if hal.outer else 0.,
        "turns":int(hal.turns),"radial_block_fraction":rad_frac,
        "tangential_block_fraction":1.-rad_frac,"reference_grade":grade,
        "tangential_grade":"sm2co17_35e" if topology.startswith("bimaterial") else None,
        "r_rotor_gap_mm":41. if hal.outer else 35.,
        "r_stator_gap_mm":40.3 if hal.outer else 35.6,
        "air_gap_mm":.7 if hal.outer else .6}

def check_geometry(c):
    ei,eo=c.enclosure;mi,mo=c.mag
    # Compare actual rotor and enclosure radii, including the inner yoke.
    if c.outer:
        assert ei<mi<mo<=mo+c.bi_mm+c.sleeve_mm<eo
    else:
        assert ei<mi-c.bi_mm<=mi<mo<=35.<eo
    assert c.turns in (15,25)

def block_br(grade,T):
    m=material(grade,False)
    if isinstance(m,NativeMaterial):
        br=float(m.model.J_descending(0.,T))
    else:
        assert isinstance(m,LoopModel)
        br=float(m.br(T))
    assert math.isfinite(br) and br>0.
    return br

def solve_reference(job):
    motor,grade,T=job
    c=ref_case(motor,grade);check_geometry(c)
    e=Engine(c)
    oc=e.solve(T,[0.,0.,0.],res_tol=1e-6)
    out={"B1_gap_T":float(oc["B1_gap_T"]),"residual":float(oc["residual"])}
    assert out["B1_gap_T"]>0. and 0.<=out["residual"]<1e-6
    return out

def solve_leaf(job,ref_oc):
    topology,motor,grade,T=job
    c=hal_case(topology,motor,grade);check_geometry(c)
    e=Engine(c)
    T_ang=150. if not c.outer and c.tm_mm>=5. else T
    angle,_=mtpa(e,T_ang)
    d_angle=demagnetizing_angle(e,T_ang,angle)
    e.A.x.array[:]=e.mtpa_oc_A;e.A.x.scatter_forward()
    oc=e.solve(T,[0.,0.,0.],res_tol=1e-6)
    hp_oc=e.last[1][2].copy();A_oc=e.A.x.array.copy()
    oc.update(e.demag()[0])
    I_probe=2. if c.outer else 4.
    e.A.x.array[:]=A_oc;e.A.x.scatter_forward()
    probe=e.solve(T,e.currents(I_probe,d_angle),res_tol=1e-6)
    assert probe["B1_gap_T"]<oc["B1_gap_T"]
    hp_probe=e.last[1][2].copy()
    probe.update(e.demag()[0])
    assert oc["B1_gap_T"]>0. and ref_oc["B1_gap_T"]>0.
    dh_opp_kAm=np.maximum(0.,hp_oc-hp_probe)/1000.
    def block(zone,grade_name):
        mask=e.mag_q & ((e.seg_q==0) if zone=="radial" else (e.seg_q!=0))
        dh_q99=weighted_quantile(dh_opp_kAm[mask],e.q_weight[mask],.99)
        slope_A=float(dh_q99/I_probe)
        slope_Aturn=float(slope_A/c.turns)
        assert math.isclose(slope_Aturn*c.turns,slope_A,rel_tol=1e-12)
        return {
            "h_self_ref_kAm":float(oc[f"{zone}_Hopp_q99_kAm"]),
            "h_self_q95_kAm":float(oc[f"{zone}_Hopp_q95_kAm"]),
            "ref_br_T":block_br(grade_name,T),"probe_I_peak_A":float(I_probe),
            "h_arm_slope_kAm_per_Aturn":float(slope_Aturn),
            "h_arm_slope_kAm_per_A":float(slope_A)}
    leaf={
        "ref_temp_C":float(T),"reference_geometry":geometry(topology,motor,grade),
        "b1_ratio_vs_matched_radial":float(oc["B1_gap_T"]/ref_oc["B1_gap_T"]),
        "oc_b1_T":float(oc["B1_gap_T"]),"ref_radial_oc_b1_T":float(ref_oc["B1_gap_T"]),
        "radial_block":block("radial",c.radial),
        "tangential_block":block("oblique",c.tangential),
        "max_residual":float(max(oc["residual"],probe["residual"],ref_oc["residual"])),
        "probe_switched_area_delta_pct":float(probe["all_switched_area_pct"]-oc["all_switched_area_pct"])}
    validate_leaf(job,leaf)
    return leaf

def validate_leaf(job,leaf):
    topology,motor,grade,T=job
    assert set(leaf)==LEAF_KEYS and set(leaf["reference_geometry"])==GEOMETRY_KEYS
    assert leaf["reference_geometry"]==geometry(topology,motor,grade)
    assert leaf["ref_temp_C"]==T and 0.<=leaf["max_residual"]<1e-6
    assert leaf["oc_b1_T"]>0. and leaf["ref_radial_oc_b1_T"]>0.
    assert math.isclose(leaf["b1_ratio_vs_matched_radial"],
                        leaf["oc_b1_T"]/leaf["ref_radial_oc_b1_T"],rel_tol=1e-12)
    for block in ("radial_block","tangential_block"):
        b=leaf[block]
        assert set(b)==BLOCK_KEYS and b["ref_br_T"]>0.
        assert b["probe_I_peak_A"]==(2. if MOTORS[motor][1]==25 else 4.)
        assert math.isclose(b["h_arm_slope_kAm_per_Aturn"]*MOTORS[motor][1],
                            b["h_arm_slope_kAm_per_A"],rel_tol=1e-12)
        assert b["h_arm_slope_kAm_per_A"]>0.
    serialized=json.dumps(leaf,allow_nan=False)
    assert "Rung" not in serialized and "/home/" not in serialized

def jobs():
    refs=[(motor,grade,T) for motor in MOTORS for grade in GRADES for T in TEMPS]
    leaves=[(topology,*ref) for topology in TOPOLOGIES for ref in refs]
    return refs,leaves

def validate_overrides(overrides):
    assert set(overrides)==set(TOPOLOGIES)
    for topology in TOPOLOGIES:
        assert set(overrides[topology])==set(MOTORS)
        for motor in MOTORS:
            assert set(overrides[topology][motor])==set(GRADES)
            for grade in GRADES:
                cards=overrides[topology][motor][grade]
                assert set(cards)=={str(int(T)) for T in TEMPS}
                for T in TEMPS:validate_leaf((topology,motor,grade,T),cards[str(int(T))])

def code_signature():
    files=(Path(__file__),BASE/"scripts/halbach_fem_core.py",
           BASE/"scripts/run_halbach_wave2b.py",BASE/"scripts/wave2b_constitutive.c",
           BASE/"scripts/wave2b_constitutive.so",Path(materials_model.__file__),
           Path(gl80_solver.__file__),Path(benchmark_curves.__file__))
    return hashlib.sha256(json.dumps(
        {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        sort_keys=True,allow_nan=False).encode()).hexdigest()

def checkpoint_path(kind,job):
    return CKPT/(kind+"_"+"_".join(str(int(x)) if isinstance(x,float) else x for x in job)+".json")

def atomic_json(path,payload):
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w") as f:
        json.dump(payload,f,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def read_checkpoint(kind,job,code_sig):
    path=checkpoint_path(kind,job)
    if not path.is_file():return None
    try:
        payload=json.loads(path.read_text())
        if payload.get("code_sig")!=code_sig or payload.get("job")!=list(job):return None
        result=payload["result"]
        if kind=="leaf":validate_leaf(job,result)
        else:
            assert set(result)=={"B1_gap_T","residual"}
            assert result["B1_gap_T"]>0. and 0.<=result["residual"]<1e-6
        json.dumps(result,allow_nan=False)
        return result
    except (OSError,ValueError,KeyError,TypeError,AttributeError,AssertionError):
        print(f"Wave 2C invalid checkpoint: {path.name}; recomputing",flush=True)
        return None

def build_wave2c_overrides():
    """Return all 48 verified cards; retain checkpoints until JSON commit."""
    code_sig=code_signature()
    CKPT.mkdir(parents=True,exist_ok=True)
    refs,leaves=jobs()
    ref_results={};leaf_results={};started=perf_counter()
    pool=ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context("spawn"))
    try:
        def stage(kind,job_list,dest,submit):
            futures={}
            for job in job_list:
                cached=read_checkpoint(kind,job,code_sig)
                if cached is None:futures[submit(job)]=job
                else:dest[job]=cached
            for future in as_completed(futures):
                job=futures[future];result=future.result()
                atomic_json(checkpoint_path(kind,job),{"code_sig":code_sig,"job":list(job),"result":result})
                dest[job]=result
                print(f"Wave 2C {kind} [{len(dest)}/{len(job_list)}] {job} ({perf_counter()-started:.1f}s)",flush=True)
        stage("ref",refs,ref_results,lambda job:pool.submit(solve_reference,job))
        stage("leaf",leaves,leaf_results,lambda job:pool.submit(solve_leaf,job,ref_results[job[1:]]))
    except BaseException:
        for proc in list((getattr(pool,"_processes",None) or {}).values()):
            if proc.is_alive():proc.terminate()
        pool.shutdown(wait=False,cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    overrides={}
    for topology,motor,grade,T in leaves:
        overrides.setdefault(topology,{}).setdefault(motor,{}).setdefault(grade,{})[str(int(T))]=leaf_results[(topology,motor,grade,T)]
    validate_overrides(overrides)
    return overrides

def cleanup_wave2c_checkpoints():
    """Only called after the completed JSON has been committed and read back."""
    if CKPT.exists():shutil.rmtree(CKPT)

def main():
    code_sig=code_signature()
    overrides=build_wave2c_overrides()
    _,leaves=jobs()
    payload=json.loads(OUTPUT.read_text()) if OUTPUT.is_file() else {}
    payload["wave2c_fem_overrides"]=overrides
    payload["wave2c_overrides_provenance"]={
        "card_count":len(leaves),"topologies":list(TOPOLOGIES),
        "code_signature":code_sig,
        "max_residual":float(max(overrides[topology][motor][grade][str(int(T))]["max_residual"]
                                 for topology,motor,grade,T in leaves)),
        "armature_slope_basis":"area_weighted_q99_local_opposing_armature_increment_max_0_Hpar_oc_minus_Hpar_probe_per_Aturn",
        "status":"wave2b_fem_overrides_verified"}
    atomic_json(OUTPUT,payload)
    validate_overrides(json.loads(OUTPUT.read_text())["wave2c_fem_overrides"])
    cleanup_wave2c_checkpoints()
    print("Wave 2C FEM overrides committed: 48 cards",flush=True)

if __name__=="__main__":main()
