"""
Transcrição com OpenAI Whisper (local).
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
import os
import logging
import whisper  # pacote "openai-whisper"
import torch

logger = logging.getLogger("wiset.transcription")


class AudioTranscription:
    def __init__(self, model_name: str | None = None, language: str | None = "pt") -> None:
        """
        :param model_name: tiny/base/small/medium/large (default: env WHISPER_MODEL ou 'base')
        :param language: código do idioma (default: 'pt')
        """
        self.model_name = model_name or os.getenv("WHISPER_MODEL", "base")
        self.language = language
        logger.info("Carregando modelo Whisper: %s", self.model_name)
        self.model = whisper.load_model(self.model_name)
        logger.info("Modelo Whisper carregado com sucesso (device=%s)", "cuda" if torch.cuda.is_available() else "cpu")

    def transcribe_file(self, wav_path: Path) -> Dict[str, Any]:
        """
        Transcreve um arquivo WAV (PCM 16kHz mono).
        Retorna: dict com texto e segmentos.
        """
        logger.info("Transcrevendo: %s", wav_path)
        result = self.model.transcribe(str(wav_path), language=self.language, fp16=False)
        text = (result.get("text") or "").strip()
        segments = result.get("segments") or []
        logger.info("Transcrição concluída (%d segmentos)", len(segments))
        return {"text": text, "segments": segments}