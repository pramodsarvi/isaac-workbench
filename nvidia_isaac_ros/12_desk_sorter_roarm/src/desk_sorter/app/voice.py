"""Optional speech input: faster-whisper (pip install faster-whisper; needs ffmpeg for browser webm audio).
Only loaded with `./run.sh --voice`. Not required, not tested in CI (no model download on CPU tests)."""
import os
import tempfile


class WhisperVoice:
    def __init__(self, model="base.en", device="auto", compute_type="int8"):
        from faster_whisper import WhisperModel  # optional dependency

        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio_bytes):
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
            f.write(audio_bytes)
            path = f.name
        try:
            segs, _ = self.model.transcribe(path, language="en", vad_filter=True)
            return " ".join(s.text.strip() for s in segs).strip()
        finally:
            os.unlink(path)
