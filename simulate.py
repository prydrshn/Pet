# simulate.py
import pybullet as p
import pybullet_data
import time
import threading
import math
from queue import Queue, Empty
from tts_utils import speak_async

class PetDaemon:
    def __init__(self):
        self._q = Queue()
        self._thread = None
        self._running = threading.Event()
        self._client = None
        self._pet = None
        self._lock = threading.Lock()
        self._current_mood = "neutral"

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._running.set()
        self._thread = threading.Thread(target=self._main_loop, daemon=True)
        self._thread.start()
        print("[PetDaemon] started")

    def stop(self):
        self._running.clear()
        if self._thread:
            self._thread.join(timeout=2.0)
        # ensure phys server disconnected
        try:
            if self._client is not None and p.isConnected():
                p.disconnect(self._client)
        except Exception:
            pass
        print("[PetDaemon] stopped")

    def send_mood(self, mood: str):
        try:
            self._q.put_nowait(mood)
        except Exception:
            pass

    def _ensure_connected(self):
        """Ensure pybullet connection exists; try to (re)connect if needed."""
        if self._client is None or not p.isConnected():
            try:
                self._client = p.connect(p.GUI)
                p.setAdditionalSearchPath(pybullet_data.getDataPath())
                p.resetSimulation()
                p.setGravity(0,0,-9.8)
                p.setRealTimeSimulation(0)
                # reacquire or reload world
                p.loadURDF("plane.urdf")
                # reload pet URDF
                startPos = [0,0,0.1]
                startOrientation = p.getQuaternionFromEuler([0,0,0])
                try:
                    self._pet = p.loadURDF("r2d2.urdf", startPos, startOrientation, useFixedBase=False)
                except Exception:
                    self._pet = None
                # create static bowls (will duplicate on reconnect but it's OK for demo)
                bowl_visual = p.createVisualShape(p.GEOM_CYLINDER, radius=0.2, length=0.05, rgbaColor=[0.8,0.5,0.2,1])
                bowl_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.2, height=0.05)
                p.createMultiBody(baseMass=0, baseCollisionShapeIndex=bowl_col, baseVisualShapeIndex=bowl_visual, basePosition=[0.8, 0.4, 0.025])
                p.createMultiBody(baseMass=0, baseCollisionShapeIndex=bowl_col, baseVisualShapeIndex=bowl_visual, basePosition=[0.8, -0.4, 0.025])
                print("[PetDaemon] (re)connected PyBullet")
            except Exception as e:
                print("[PetDaemon] could not connect to PyBullet:", e)

    def _move_toward(self, pet, target, steps=240):
        for i in range(steps):
            if not p.isConnected():
                break
            pos, _ = p.getBasePositionAndOrientation(pet)
            dir_vec = [target[0]-pos[0], target[1]-pos[1], 0]
            dist = math.hypot(dir_vec[0], dir_vec[1])
            if dist < 0.02:
                break
            vx = (dir_vec[0]/(dist+1e-9)) * 0.8
            vy = (dir_vec[1]/(dist+1e-9)) * 0.8
            p.resetBaseVelocity(pet, [vx, vy, 0])
            p.stepSimulation()
            time.sleep(1./240.)
        if p.isConnected():
            p.resetBaseVelocity(pet, [0,0,0])
            for _ in range(30):
                p.stepSimulation()
                time.sleep(1./240.)

    def _idle_animation(self, pet, t):
        if not p.isConnected():
            return
        if self._current_mood == "happy":
            orient = p.getQuaternionFromEuler([0, 0, math.sin(t)*0.6])
        elif self._current_mood == "sad":
            orient = p.getQuaternionFromEuler([0, 0, 0])
        elif self._current_mood == "angry":
            orient = p.getQuaternionFromEuler([0, 0, math.sin(3*t)])
        else:
            orient = p.getQuaternionFromEuler([0, 0, math.sin(t)*0.1])
        pos = [0, 0, 0.1 + 0.01*math.sin(t*1.3)]
        try:
            p.resetBasePositionAndOrientation(pet, pos, orient)
        except Exception:
            pass

    def _main_loop(self):
        # try to connect at start
        self._ensure_connected()
        t0 = time.time()
        last_idle_t = 0.0

        while self._running.is_set():
            # try to reconnect if needed
            if not p.isConnected():
                self._ensure_connected()

            try:
                mood = self._q.get(timeout=0.02)
            except Empty:
                mood = None

            if mood is not None:
                self._current_mood = mood
                phrase = {
                    "happy": "Yay! I am happy to see you!",
                    "sad": "I feel a bit down... care to pet me?",
                    "angry": "Grr... I am upset!",
                    "fearful": "Oh! I'm scared!",
                    "surprised": "Wow! What a surprise!",
                    "neutral": "Hello there.",
                    "calm": "I am calm and relaxed.",
                    "disgust": "Hmm, I don't like that."
                }.get(mood, "Hello!")

                # Speak first (non-blocking), give tiny time to start, then move
                speak_async(phrase)
                time.sleep(0.4)  # small delay so TTS starts before movement

                if self._pet is not None and p.isConnected():
                    if mood == "happy":
                        for _ in range(60):
                            self._idle_animation(self._pet, time.time()-t0)
                            p.stepSimulation(); time.sleep(1./240.)
                        self._move_toward(self._pet, [0.8, 0.4, 0.1])
                        self._move_toward(self._pet, [0.0, 0.0, 0.1])
                    elif mood == "sad":
                        for _ in range(80):
                            self._idle_animation(self._pet, time.time()-t0)
                            p.stepSimulation(); time.sleep(1./240.)
                        self._move_toward(self._pet, [0.8, -0.4, 0.1])
                        self._move_toward(self._pet, [0.0, 0.0, 0.1])
                    elif mood == "angry":
                        for _ in range(160):
                            self._idle_animation(self._pet, time.time()-t0)
                            p.stepSimulation(); time.sleep(1./240.)
                    else:
                        for _ in range(80):
                            self._idle_animation(self._pet, time.time()-t0)
                            p.stepSimulation(); time.sleep(1./240.)
                # finished reaction; continue to idle
            else:
                if self._pet is not None and p.isConnected():
                    now = time.time()-t0
                    if now - last_idle_t > 0.016:
                        self._idle_animation(self._pet, now)
                        last_idle_t = now
                # Always step simulation if connected
                if p.isConnected():
                    p.stepSimulation()
                time.sleep(1./240.)

        # cleanup at exit
        try:
            if self._client is not None and p.isConnected():
                p.disconnect(self._client)
        except Exception:
            pass
if __name__ == "__main__":
    # start the pet daemon only in the main process (prevents duplicate on reloader)
    pet_daemon = PetDaemon()
    pet_daemon.start()
    try:
        # turn off Flask reloader to avoid double-starting PyBullet/threads
        app.run(debug=True, use_reloader=False, port=5000)
    finally:
        # try graceful shutdown
        try:
            pet_daemon.stop()
        except Exception:
            pass
