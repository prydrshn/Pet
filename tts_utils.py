# tts_utils.py
"""
Non-blocking, robust TTS helper.
speak_async(msg) will try pyttsx3 in a dedicated thread (fresh engine per thread).
If pyttsx3 fails, it will attempt an OS-specific TTS (PowerShell on Windows, say on macOS, spd-say on Linux).
"""

import threading
import sys
import subprocess
import shlex
from typing import Optional

def _sapi_windows_speak(msg: str):
    # Use PowerShell + SAPI: runs and returns immediately since launched via subprocess
    cmd = [
        "powershell",
        "-Command",
        f"Add-Type -AssemblyName System.speech; "
        f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak([Console]::In.ReadToEnd());"
    ]
    # Pipe message to stdin of powershell command
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=False)
        p.stdin.write(msg.encode("utf-8"))
        p.stdin.close()
    except Exception as e:
        # Last resort: simple 'msg' — ignore
        print("Windows OS-TTS failed:", e)

def _os_tts(msg: str):
    try:
        if sys.platform.startswith("win"):
            _sapi_windows_speak(msg)
        elif sys.platform == "darwin":
            subprocess.Popen(["say", msg])
        else:
            # Linux: try spd-say, fallback to espeak
            try:
                subprocess.Popen(["spd-say", msg])
            except FileNotFoundError:
                try:
                    subprocess.Popen(["espeak", msg])
                except Exception as e:
                    print("OS TTS not available:", e)
    except Exception as e:
        print("OS TTS error:", e)

def _pyttsx3_worker(msg: str):
    try:
        import pyttsx3
        engine = pyttsx3.init()
        # optional: tune voice properties
        # engine.setProperty('rate', 160)
        engine.say(msg)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        # fallback to OS TTS
        # print("pyttsx3 failed, falling back to OS TTS:", e)
        _os_tts(msg)

def speak_async(msg: str, prefer_pyttsx3: bool = True):
    """Speak msg asynchronously. Non-blocking."""
    if not msg or not isinstance(msg, str):
        return
    # Use thread; each thread creates its own engine to avoid shared-runloop issues.
    if prefer_pyttsx3:
        t = threading.Thread(target=_pyttsx3_worker, args=(msg,), daemon=True)
        t.start()
    else:
        t = threading.Thread(target=_os_tts, args=(msg,), daemon=True)
        t.start()
