"""Experimental 2-D posture and mobility analysis; no video storage."""
from collections import deque
from dataclasses import dataclass
from math import atan2, degrees, hypot, acos, isfinite


@dataclass(frozen=True)
class Observation:
    hip_x: float
    hip_y: float
    torso_length: float
    tilt: float  # degrees from image vertical, 0 upright / 90 horizontal
    posture: str


@dataclass(frozen=True)
class Status:
    posture: str = 'UNKNOWN'
    activity: str = 'UNKNOWN'
    tilt: float | None = None
    speed: float | None = None
    alert: str = 'NONE'
    event: bool = False


def midpoint(a, b):
    return ((a[0]+b[0])/2, (a[1]+b[1])/2)


def angle(a, b, c):
    u, v = (a[0]-b[0], a[1]-b[1]), (c[0]-b[0], c[1]-b[1])
    size = hypot(*u)*hypot(*v)
    if size < 1e-6:
        return None
    return degrees(acos(max(-1., min(1., (u[0]*v[0]+u[1]*v[1])/size))))


def extract_observation(landmarks, width, height):
    """Use reliable visible points, in pixels to correct for image aspect ratio."""
    if not landmarks or len(landmarks) < 33 or min(width, height) <= 0:
        return None
    def point(i):
        p = landmarks[i]
        if not all(isfinite(v) for v in (p.x, p.y)):
            return None
        if any(v is not None and (not isfinite(v) or v < .5)
               for v in (p.visibility, p.presence)):
            return None
        if not (0 <= p.x < 1 and 0 <= p.y < 1):
            return None
        return (p.x*width, p.y*height)
    shoulders, hips = [point(i) for i in (11,12)], [point(i) for i in (23,24)]
    if any(p is None for p in shoulders+hips):
        return None
    s, h = midpoint(*shoulders), midpoint(*hips)
    dx, dy = s[0]-h[0], s[1]-h[1]
    length = hypot(dx,dy)
    if length < .04*height:
        return None
    tilt = degrees(atan2(abs(dx),abs(dy)))
    knees = []
    for hip, k, a in ((hips[0],25,27),(hips[1],26,28)):
        knee, ankle = point(k),point(a)
        if knee is not None and ankle is not None:
            theta = angle(hip,knee,ankle)
            if theta is not None:
                knees.append(theta)
    if tilt >= 60:
        posture = 'HORIZONTAL'
    elif tilt <= 35 and dy < 0 and knees and min(knees) >= 150:
        posture = 'STANDING'
    elif tilt <= 45 and dy < 0 and knees and min(knees) <= 125:
        posture = 'BENT KNEES / SEATED'
    elif tilt <= 35 and dy < 0:
        posture = 'UPRIGHT'
    else:
        posture = 'LEANING / OTHER'
    return Observation(h[0],h[1],length,tilt,posture)


class Monitor:
    """Detect a rapid drop from upright to horizontal followed by persistence.

    All intervals use elapsed source time, not frame counts. The thresholds are
    experimental, not medically validated. Camera should be fixed and upright.
    """
    def __init__(self, fall_window=1.5, drop_threshold=.5, hold=.7,
                 movement_threshold=.25, recovery=.5):
        self.fall_window, self.drop_threshold = fall_window, drop_threshold
        self.hold, self.movement_threshold, self.recovery = hold, movement_threshold, recovery
        self.history = deque()
        self.candidate_since = None
        self.recovery_since = None
        self.latched = False
        self.last_time = None
        self.last_seen = None

    def update(self, obs: Observation | None, t: float) -> Status:
        if self.last_time is not None and t <= self.last_time:
            raise ValueError('Timestamps must strictly increase.')
        self.last_time = t
        if obs is None:
            self.history.clear()
            self.candidate_since = self.recovery_since = None
            self.last_seen = None
            return Status(alert='POSSIBLE FALL (LATCHED)' if self.latched else 'NONE')
        if self.last_seen is not None and t-self.last_seen > .5:
            self.history.clear()
            self.candidate_since = self.recovery_since = None
        self.last_seen = t
        while self.history and t-self.history[0][0] > self.fall_window:
            self.history.popleft()
        speed = None
        # Compare against a sample at least 0.25 seconds old, to reduce jitter.
        past = next(((ts, p) for ts,p in reversed(self.history) if t-ts >= .25),None)
        if past:
            ts,p = past
            speed = hypot(obs.hip_x-p.hip_x,obs.hip_y-p.hip_y)/(max(p.torso_length,1)*(t-ts))
        activity = 'UNKNOWN' if speed is None else ('MOVING' if speed >= self.movement_threshold else 'STILL')
        horizontal = obs.posture == 'HORIZONTAL'
        upright = obs.tilt <= 35 and obs.posture in ('STANDING','UPRIGHT','BENT KNEES / SEATED')
        event = False
        if self.latched:
            if upright:
                if self.recovery_since is None:
                    self.recovery_since = t
                if t-self.recovery_since >= self.recovery:
                    self.latched = False
                    self.recovery_since = None
                    self.history.clear()
            else:
                self.recovery_since = None
        elif horizontal:
            if self.candidate_since is None:
                for ts,p in self.history:
                    if (p.tilt <= 35 and p.posture in ('STANDING','UPRIGHT','BENT KNEES / SEATED')
                            and (obs.hip_y-p.hip_y)/max(p.torso_length,1) >= self.drop_threshold):
                        self.candidate_since = t
                        break
            if self.candidate_since is not None and t-self.candidate_since >= self.hold:
                self.latched = event = True
                self.candidate_since = None
        else:
            self.candidate_since = None
        self.history.append((t,obs))
        alert = 'POSSIBLE FALL (LATCHED)' if self.latched else ('CHECKING FALL' if self.candidate_since is not None else 'NONE')
        return Status(obs.posture,activity,obs.tilt,speed,alert,event)
