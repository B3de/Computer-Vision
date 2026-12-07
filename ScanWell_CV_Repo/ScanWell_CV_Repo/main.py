"""Run ScanWell CV: live or recorded single-person pose and mobility prototype."""
import argparse
import csv
from collections import deque
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter
import cv2
from scanwell.drawing import draw_skeleton
from scanwell.model import MODEL_PATH
from scanwell.pose import PoseDetector
from scanwell.analysis import Monitor, extract_observation

WINDOW_NAME = 'ScanWell - CV Prototype'


def open_camera(index, backend):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW if backend == 'dshow' else cv2.CAP_ANY)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError('Cannot open webcam. Try --camera 1 or --backend auto.')
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    return camera


def draw_panel(frame, status, fps, count):
    tilt = '--' if status.tilt is None else f'{status.tilt:.1f} deg'
    speed = '--' if status.speed is None else f'{status.speed:.2f} torso/s'
    lines = [f'ScanWell | FPS: {fps:.1f}', f'Posture: {status.posture}',
             f'Activity: {status.activity} | {speed}', f'Torso tilt: {tilt}',
             f'Alert: {status.alert} | Events: {count}', 'Q: quit | Experimental prototype']
    scale = min(.60,frame.shape[1]/900)
    step = max(16,int(35*scale))
    overlay = frame.copy()
    cv2.rectangle(overlay,(0,0),(frame.shape[1],min(frame.shape[0]-1,step*len(lines)+8)),(20,20,20),-1)
    cv2.addWeighted(overlay,.72,frame,.28,0,frame)
    for i,line in enumerate(lines):
        color = (70,80,255) if i==4 and status.alert != 'NONE' else (245,245,245)
        cv2.putText(frame,line,(8,step*(i+1)),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def run(args):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError('Pose model missing. Run: python -m scanwell.model')
    camera = detector = log = None
    count = frames = poses = 0
    start = perf_counter()
    try:
        detector = PoseDetector(MODEL_PATH)
        camera = cv2.VideoCapture(args.video) if args.video else open_camera(args.camera,args.backend)
        if not camera.isOpened():
            raise RuntimeError('Cannot open input video.')
        source_fps = camera.get(cv2.CAP_PROP_FPS) if args.video else None
        if args.video and not (source_fps and 0 < source_fps < 1000):
            raise ValueError('Video has invalid FPS metadata; use a constant-frame-rate clip.')
        monitor = Monitor()
        path = Path(args.log_dir)
        path.mkdir(parents=True,exist_ok=True)
        session = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        log_path = path/f'{session}_events.csv'
        log = log_path.open('w',newline='',encoding='utf-8')
        writer = csv.writer(log)
        writer.writerow(['source_elapsed_s','event','posture','activity','torso_tilt_deg','hip_speed_torso_per_s'])
        previous_state = None
        previous_timestamp = -1
        times = deque(maxlen=30)
        start = perf_counter()
        if not args.headless:
            cv2.namedWindow(WINDOW_NAME,cv2.WINDOW_AUTOSIZE)
        while True:
            ok,frame = camera.read()
            if not ok or frame is None:
                if args.video: break
                raise RuntimeError('Cannot read a webcam frame.')
            t = frames/source_fps if args.video else perf_counter()-start
            timestamp = max(int(t*1000),previous_timestamp+1)
            previous_timestamp = timestamp
            t = timestamp/1000
            result = detector.detect(frame,timestamp)
            landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
            obs = extract_observation(landmarks,frame.shape[1],frame.shape[0])
            status = monitor.update(obs,t)
            frames += 1
            poses += int(obs is not None)
            count += int(status.event)
            state = (status.posture,status.activity,status.alert)
            if status.event or state != previous_state:
                writer.writerow([f'{t:.3f}','POSSIBLE_FALL' if status.event else 'STATE_CHANGE',
                                 status.posture,status.activity,status.tilt,status.speed])
                log.flush()
                previous_state = state
            if status.event:
                print(f'Possible fall at {t:.2f}s (experimental alert)')
            times.append(perf_counter())
            elapsed = times[-1]-times[0]
            fps = (len(times)-1)/elapsed if elapsed>0 else 0.0
            if not args.headless:
                draw_skeleton(frame,result)
                draw_panel(frame,status,fps,count)
                cv2.imshow(WINDOW_NAME,frame)
                if cv2.waitKey(1)&0xff in (ord('q'),ord('Q')): break
                if cv2.getWindowProperty(WINDOW_NAME,cv2.WND_PROP_VISIBLE)<1: break
        print(f'Event log: {log_path}')
    finally:
        elapsed = max(perf_counter()-start,1e-6)
        if log: log.close()
        if camera is not None: camera.release()
        try:
            if detector is not None: detector.close()
        finally:
            if not args.headless: cv2.destroyAllWindows()
        if frames:
            print(f'Frames: {frames}; usable pose: {poses} ({poses/frames:.1%}); '
                  f'possible falls: {count}; average processing-loop FPS: {frames/elapsed:.2f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--backend',choices=('dshow','auto'),default='dshow')
    parser.add_argument('--video',help='Use a constant-frame-rate video instead of webcam')
    parser.add_argument('--headless',action='store_true',help='Process video without a GUI')
    parser.add_argument('--log-dir',default='logs')
    args = parser.parse_args()
    if args.headless and not args.video:
        parser.error('--headless requires --video')
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except (OSError,RuntimeError,ValueError,cv2.error) as error:
        print(f'ScanWell: {error}',file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
