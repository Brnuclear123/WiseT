"""
Ingestão e normalização de áudios.
- Salva uploads
- Converte qualquer formato para WAV PCM 16kHz mono
"""

from __future__ import annotations
import os
import uuid
from pathlib import Path
from typing import Tuple
from werkzeug.utils import secure_filename
from pydub import AudioSegment
import logging

from .utils import ensure_dirs, UPLOADS_DIR, allowed_file

logger = logging.getLogger("wiset.ingestion")


class AudioIngestion:
    def __init__(self, uploads_dir: Path | None = None) -> None:
        ensure_dirs()
        self.uploads_dir = uploads_dir or UPLOADS_DIR

    def save_upload(self, file_storage) -> Path:
        """
        Salva o arquivo enviado via Flask (werkzeug FileStorage).
        """
        filename = secure_filename(file_storage.filename or f"audio_{uuid.uuid4().hex}")
        if not allowed_file(filename):
            raise ValueError(f"Extensão não permitida: {filename}")

        dest = self.uploads_dir / f"{uuid.uuid4().hex}_{filename}"
        file_storage.save(dest)
        logger.info("Upload salvo em: %s", dest)
        return dest

    def convert_to_wav(self, input_path: Path) -> Path:
        """
        Converte para WAV PCM 16kHz mono (compatível com Whisper).
        """
        output_path = input_path.with_suffix("")  # remove a extensão
        output_path = Path(f"{output_path}_converted.wav")

        audio = AudioSegment.from_file(input_path)
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        audio.export(output_path, format="wav")
        logger.info("Convertido para WAV: %s", output_path)
        return output_path

    def duration_seconds(self, path: Path) -> float:
        audio = AudioSegment.from_file(path)
        return round(len(audio) / 1000.0, 3)