"""Auditable closed-loop experiments. Ground truth is evaluator-only."""
from dataclasses import asdict
import time
import numpy as np
from .world import World,Config
from .vision import perceive
from .planning import Controller

SCENARIOS=("crossing","blind_crossing","camera_dropout","turning")
MODES=("direct","point","belief")

def episode(seed,scenario,mode,keep_frames=False,cfg=Config()):
    w=World(seed,scenario,cfg);control=Controller(mode,cfg);trace=[];frames=[]
    latency=[]
    for step in range(cfg.max_steps):
        rgb=w.render()
        # Simulator-only truth is logged separately *after* the controller has acted.
        st=time.perf_counter()
        obs=perceive(rgb);plan=control.decide(obs)
        latency.append((time.perf_counter()-st)*1000)
        if keep_frames:frames.append(rgb)
        row={"step":step,"t":round(w.t,3),"perception":{"calibrated":obs.calibrated,
             "reason":obs.reason,"heldout_error_m":obs.check_error,
             "measurements":{k:v.tolist() for k,v in obs.measurements.items()}},
             "belief":control.status(),"plan":{"command":plan.cmd.tolist(),"state":plan.state,
             "candidates":plan.candidates,"rejected":plan.rejected,"rollout_clearance_m":plan.clearance},
             "truth":{"robot":w.robot.tolist(),"obstacle":w.obstacle().tolist(),"goal":w.goal.tolist()}}
        w.step(plan.cmd)
        row["outcome"]={"collision":w.collided,"goal":w.reached,"min_clearance_m":w.min_clearance}
        trace.append(row)
        if w.collided or w.reached:break
    report={"seed":seed,"scenario":scenario,"mode":mode,"success":w.reached and not w.collided,
            "collision":w.collided,"time_s":round(w.t,3),"min_clearance_m":round(float(w.min_clearance),5),
            "distance_from_goal_m":round(float(np.linalg.norm(w.robot-w.goal)),5),
            "path_length_m":round(w.path_length,5),
            "heldout_failures":sum(not x["perception"]["calibrated"] for x in trace),
            "hold_steps":sum("hold" in x["plan"]["state"] or "no_admissible" in x["plan"]["state"] for x in trace),
            "obstacle_missing_frames":sum("obstacle" not in x["perception"]["measurements"] for x in trace),
            "p50_perception_planning_ms":round(float(np.median(latency)),3)}
    return report,trace,frames

def benchmark(seeds=4,start_seed=21,scenarios=SCENARIOS):
    summaries=[];examples={}
    for scenario in scenarios:
        for seed in range(start_seed,start_seed+seeds):
            for mode in MODES:
                report,trace,frames=episode(seed,scenario,mode,keep_frames=(seed==start_seed and mode=="belief"))
                summaries.append(report)
                if seed==start_seed:
                    examples[(scenario,mode)]=(report,trace,frames)
    by_mode={}
    for mode in MODES:
        rows=[r for r in summaries if r["mode"]==mode]
        by_mode[mode]={"episodes":len(rows),"successes":sum(r["success"] for r in rows),
            "collisions":sum(r["collision"] for r in rows),"timeouts":sum(not r["collision"] and not r["success"] for r in rows),
            "mean_hold_steps":round(float(np.mean([r["hold_steps"] for r in rows])),2),
            "median_min_clearance_m":round(float(np.median([r["min_clearance_m"] for r in rows])),4),
            "median_episode_p50_ms":round(float(np.median([r["p50_perception_planning_ms"] for r in rows])),3)}
    by_scenario={}
    for scenario in scenarios:
        by_scenario[scenario]={}
        for mode in MODES:
            rows=[r for r in summaries if r["mode"]==mode and r["scenario"]==scenario]
            by_scenario[scenario][mode]={"successes":sum(r["success"] for r in rows),"collisions":sum(r["collision"] for r in rows)}
    return {"seeds_per_scenario":seeds,"start_seed":start_seed,"config":asdict(Config()),"scenarios":list(scenarios),
            "by_mode":by_mode,"by_scenario":by_scenario,"episodes":summaries},examples
