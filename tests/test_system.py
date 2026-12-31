import unittest
import numpy as np
from occlusiontwin.geometry import homography,project
from occlusiontwin.world import World,Config,integrate
from occlusiontwin.vision import perceive,Perception
from occlusiontwin.tracking import Track
from occlusiontwin.planning import Controller
from occlusiontwin.experiment import episode
from occlusiontwin.replay import verify

class TestSystem(unittest.TestCase):
    def test_homography_roundtrip(self):
        a=np.array([[0,0],[3,0],[3,2],[0,2]]);b=np.array([[10,20],[305,10],[300,223],[17,235]])
        h=homography(a,b)
        np.testing.assert_allclose(project(np.linalg.inv(h),project(h,[[1.3,.8]])),[[1.3,.8]],atol=1e-8)
    def test_rgb_localization(self):
        w=World(21,"crossing");o=perceive(w.render())
        self.assertTrue(o.calibrated,o.reason)
        for key,truth in [("robot",w.robot),("obstacle",w.obstacle()),("goal",w.goal)]:
            np.testing.assert_allclose(o.measurements[key],truth,atol=.035)
    def test_camera_loss(self):
        w=World(21,"camera_dropout");w.t=3.8
        o=perceive(w.render());self.assertFalse(o.calibrated);self.assertEqual(o.reason,"missing_heldout_anchor")
    def test_optical_dropout(self):
        w=World(22,"blind_crossing");w.t=2.
        o=perceive(w.render());self.assertTrue(o.calibrated);self.assertNotIn("obstacle",o.measurements)
    def test_uncertainty_expands(self):
        t=Track();t.update(np.array([1.,.5]),.1);old=t.future(0)[1]
        for _ in range(8):t.update(None,.1)
        self.assertGreater(t.future(0)[1],old)
        self.assertAlmostEqual(t.age,.8)
    def test_actuator_bound(self):
        cfg=Config();p,v=integrate(np.zeros(2),np.zeros(2),[100,100],cfg)
        self.assertLessEqual(np.linalg.norm(v),cfg.accel*cfg.dt+1e-10)
        self.assertLessEqual(np.linalg.norm(v),cfg.speed+1e-10)
    def test_calibration_hold(self):
        w=World(21,"crossing");c=Controller("belief")
        c.decide(perceive(w.render()))
        p=c.decide(Perception(False,"test_dropout",{},None))
        self.assertEqual(p.state,"calibration_hold");np.testing.assert_allclose(p.cmd,0)
    def test_swept_collision(self):
        w=World(21,"crossing");w.robot=w.obstacle()+[.01,0]
        w.step(np.zeros(2));self.assertTrue(w.collided)
    def test_short_end_to_end(self):
        r,t,_=episode(21,"crossing","belief",cfg=Config(max_steps=10))
        self.assertEqual(len(t),10)
        self.assertIn("belief",t[0]);self.assertTrue(all(np.linalg.norm(x["plan"]["command"])<=.65+1e-8 for x in t))
        self.assertFalse(r["collision"])
        self.assertTrue(verify(t,"belief").valid)
        t[2]["plan"]["command"]=[0.99,0.]
        check=verify(t,"belief");self.assertFalse(check.valid)
        self.assertIn("control_command",check.mismatches[0]["errors"])
if __name__=="__main__":unittest.main()
