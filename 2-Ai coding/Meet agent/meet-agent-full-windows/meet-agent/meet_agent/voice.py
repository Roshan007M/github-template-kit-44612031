"""Optional voice input/output.

Input: records from the microphone until you stop talking, then transcribes with Google's free
speech recogniser (via SpeechRecognition), or locally with faster-whisper if STT_ENGINE=whisper.
Output: macOS `say`, or pyttsx3 on Windows/Linux if installed.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
from collections import deque


class Voice:
    def __init__(self, listen: bool = False, speak: bool = False, lang: str = "en-IN"):
        self.listen_enabled, self.speak_enabled, self.lang = listen, speak, lang
        self.engine = os.getenv("STT_ENGINE", "google").lower()
        self._tts = None
        self._whisper = None
        if listen:
            try:
                import numpy  # noqa: F401
                import sounddevice  # noqa: F401
                if self.engine == "whisper":
                    import faster_whisper  # noqa: F401
                else:
                    import speech_recognition  # noqa: F401
            except ImportError as e:
                raise SystemExit(f"Voice input needs extra packages ({e.name}). Run:  pip install -r requirements.txt")

    # ------------------------------------------------------------------ speaking
    def say(self, text: str):
        if not self.speak_enabled or not text:
            return
        clean = re.sub(r"https?://\S+", "", text)
        clean = clean.replace("–", " to ").replace("•", "").replace("✅", "").replace("⚠️", "")
        clean = re.sub(r"\s+", " ", clean).strip()
        if not clean:
            return
        try:
            if platform.system() == "Darwin" and shutil.which("say"):
                subprocess.run(["say", clean], check=False)
                return
            if self._tts is None:
                import pyttsx3
                self._tts = pyttsx3.init()
            self._tts.say(clean)
            self._tts.runAndWait()
        except Exception:
            self.speak_enabled = False      # no TTS available, stay quiet from now on

    # ------------------------------------------------------------------ listening
    def listen(self, wait_seconds: float = 8, max_seconds: float = 20, silence_seconds: float = 1.2) -> str | None:
        import numpy as np
        import sounddevice as sd

        rate, block = 16_000, 1_600                       # 0.1 s blocks
        rms = lambda a: float(np.sqrt(np.mean(a.astype(np.float32) ** 2)))  # noqa: E731
        frames, pre = [], deque(maxlen=4)
        with sd.InputStream(samplerate=rate, channels=1, dtype="int16", blocksize=block) as stream:
            noise = [rms(stream.read(block)[0]) for _ in range(4)]
            threshold = max(float(np.median(noise)) * 3.0, 350.0)
            started, quiet, t0 = False, 0.0, time.time()
            while True:
                data = stream.read(block)[0].copy()
                loud = rms(data) > threshold
                if not started:
                    pre.append(data)
                    if loud:
                        started = True
                        frames.extend(pre)
                    elif time.time() - t0 > wait_seconds:
                        return None
                    continue
                frames.append(data)
                quiet = 0.0 if loud else quiet + block / rate
                if quiet >= silence_seconds or time.time() - t0 > max_seconds:
                    break
        audio = np.concatenate(frames).flatten()
        return self._transcribe(audio, rate)

    def _transcribe(self, audio, rate: int) -> str | None:
        if self.engine == "whisper":
            from faster_whisper import WhisperModel
            if self._whisper is None:
                self._whisper = WhisperModel(os.getenv("WHISPER_MODEL", "base.en"), compute_type="int8")
            segments, _ = self._whisper.transcribe(audio.astype("float32") / 32768.0, language="en")
            text = " ".join(s.text.strip() for s in segments).strip()
            return text or None

        import speech_recognition as sr
        try:
            return sr.Recognizer().recognize_google(sr.AudioData(audio.tobytes(), rate, 2), language=self.lang)
        except sr.UnknownValueError:
            return None
        except sr.RequestError as e:
            raise RuntimeError(f"speech service unavailable: {e}") from e
