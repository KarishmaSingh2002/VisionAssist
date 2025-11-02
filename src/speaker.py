# src/speaker.py
import pyttsx3
import time

class Speaker:
    def __init__(self, rate=170, volume=1.0, voice_idx=None):
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)
        self.engine.setProperty("volume", volume)
        if voice_idx is not None:
            voices = self.engine.getProperty("voices")
            if 0 <= voice_idx < len(voices):
                self.engine.setProperty("voice", voices[voice_idx].id)
        # simple last-spoken memory to prevent spam
        self.last_spoken = {}
        self.cooldown = 3.0  # seconds

    def can_speak(self, key):
        now = time.time()
        last = self.last_spoken.get(key, 0)
        return (now - last) > self.cooldown

    def speak(self, text, key=None, block=False):
        """
        text: string to speak
        key: optional unique key for rate-limiting (e.g., label name)
        block: if True, block until speech done
        """
        if key is not None and not self.can_speak(key):
            return
        if key is not None:
            self.last_spoken[key] = time.time()
        # non-blocking speak:
        self.engine.say(text)
        if block:
            self.engine.runAndWait()
        else:
            # run in background thread in pyttsx3 by calling runAndWait occasionally — simple approach:
            self.engine.iterate()  # try to push event (some platforms may require runAndWait)
