"""Deterministically replay every control decision using perception logs only.

This checks consistency, not cryptographic authenticity or physical safety.
Raw images are not required: replay begins at the perception boundary.
"""
from dataclasses import dataclass
import numpy as np
from .vision import Perception
from .planning import Controller
from .world import Config

@dataclass
class ReplayCheck:
    frames:int
    mismatches:list
    @property
    def valid(self):return not self.mismatches
    def report(self):return {"valid":self.valid,"frames":self.frames,"mismatches":self.mismatches}

def verify(trace,mode,cfg=Config()):
    controller=Controller(mode,cfg);failures=[]
    for i,row in enumerate(trace):
        p=row["perception"];expected=row["plan"]
        actual=controller.decide(Perception(p["calibrated"],p["reason"],
            {k:np.asarray(v,dtype=float) for k,v in p["measurements"].items()},p["heldout_error_m"]))
        errors=[]
        if row["step"]!=i or abs(row["t"]-i*cfg.dt)>1e-6:errors.append("step_or_timestamp")
        if actual.state!=expected["state"]:errors.append("decision_state")
        if not np.allclose(actual.cmd,expected["command"],atol=1e-8,rtol=1e-8):errors.append("control_command")
        if actual.rejected!=expected["rejected"] or actual.candidates!=expected["candidates"]:errors.append("candidate_counts")
        recorded=expected["rollout_clearance_m"]
        if actual.clearance is None or recorded is None:
            if actual.clearance!=recorded:errors.append("clearance_none")
        elif not np.isclose(actual.clearance,recorded,atol=1e-8):errors.append("clearance")
        if np.linalg.norm(actual.cmd)>cfg.speed+1e-8:errors.append("actuator_bound")
        if errors:failures.append({"step":i,"errors":errors})
    return ReplayCheck(len(trace),failures)
