import threading

def speak_async(text):
    def _speak():
        import pyttsx3
        engine = pyttsx3.init(driverName="sapi5")
        engine.setProperty('rate', 175)
        engine.setProperty('volume', 1.0)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=_speak, daemon=True).start()
