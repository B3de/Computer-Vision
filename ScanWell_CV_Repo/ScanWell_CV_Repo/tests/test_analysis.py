import unittest
from types import SimpleNamespace
from scanwell.analysis import Monitor, Observation, extract_observation


def upright(x=100,y=100): return Observation(x,y,50,0,'STANDING')
def horizontal(y=150): return Observation(130,y,50,85,'HORIZONTAL')

class MonitorTests(unittest.TestCase):
    def test_fall_and_no_repeated_alert(self):
        m=Monitor()
        for i in range(5): m.update(upright(),i*.1)
        self.assertEqual(m.update(horizontal(),.5).alert,'CHECKING FALL')
        events=[m.update(horizontal(),i*.1).event for i in range(6,21)]
        self.assertEqual(sum(events),1)
    def test_already_horizontal(self):
        m=Monitor()
        self.assertFalse(any(m.update(horizontal(),i*.1).event for i in range(20)))
    def test_no_drop(self):
        m=Monitor()
        m.update(upright(),0)
        self.assertFalse(any(m.update(horizontal(110),i*.1).event for i in range(1,20)))
    def test_lost_pose_cancels_candidate(self):
        m=Monitor(); m.update(upright(),0); m.update(horizontal(),.1)
        m.update(None,.2)
        self.assertFalse(any(m.update(horizontal(),i*.1).event for i in range(3,20)))
    def test_recovery_allows_new_event(self):
        m=Monitor()
        for i in range(5): m.update(upright(),i*.1)
        a=[m.update(horizontal(),i*.1).event for i in range(5,20)]
        for i in range(20,30): m.update(upright(),i*.1)
        b=[m.update(horizontal(),i*.1).event for i in range(30,45)]
        self.assertEqual(sum(a+b),2)
    def test_still_and_moving(self):
        m=Monitor(); m.update(upright(),0)
        self.assertEqual(m.update(upright(),.3).activity,'STILL')
        self.assertEqual(m.update(upright(130),.6).activity,'MOVING')
    def test_geometry(self):
        points=[SimpleNamespace(x=.5,y=.5,visibility=0.,presence=1.) for _ in range(33)]
        for i,x,y in [(11,.45,.25),(12,.55,.25),(23,.45,.5),(24,.55,.5),(25,.45,.7),(26,.55,.7),(27,.45,.9),(28,.55,.9)]:
            points[i]=SimpleNamespace(x=x,y=y,visibility=1.,presence=1.)
        o=extract_observation(points,640,480)
        self.assertEqual(o.posture,'STANDING')
        self.assertAlmostEqual(o.tilt,0)
        points[11].visibility=.1
        self.assertIsNone(extract_observation(points,640,480))

if __name__=='__main__': unittest.main()
