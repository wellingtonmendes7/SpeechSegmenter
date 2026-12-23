# Third-party software and models

The repository contains original orchestration, segmentation and annotation code.
It does not bundle third-party source trees, model weights, audio or private stimuli.

- OpenAI Whisper (code and model weights): MIT.
  https://github.com/openai/whisper/blob/main/LICENSE
- SYSTRAN faster-whisper: MIT.
  https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE
- CTranslate2: MIT. https://github.com/OpenNMT/CTranslate2
- Converted multilingual medium model: MIT, as stated on the model card.
  https://huggingface.co/Systran/faster-whisper-medium
- Silero VAD (optional, as distributed with faster-whisper): MIT.
  https://github.com/snakers4/silero-vad

Other dependencies have their own license terms. Installed packages retain
their upstream notices. See upstream repositories for full notices if
redistributing their code or model weights.
