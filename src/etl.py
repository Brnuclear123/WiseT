"""
Módulo ETL do WiseT
Gera CSV consolidado com transcrições + estatísticas agregadas
Ideal para análise em BI e notebooks
"""

from __future__ import annotations
import pandas as pd
import logging
from pathlib import Path
from datetime import datetime
from textblob import TextBlob
from typing import List, Dict, Any
import uuid

logger = logging.getLogger("wiset.etl")


class DataETL:
    def __init__(self, output_dir: Path | str | None = None) -> None:
        from .utils import DATA_DIR
        self.output_dir = Path(output_dir) if output_dir else DATA_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"ETL inicializado. Saída em: {self.output_dir}")

    def save_transcriptions(
        self, 
        file_name: str, 
        segments: List[Dict[str, Any]], 
        duracao_total: float
    ) -> Path:
        """
        Gera um único CSV consolidado com transcrição + estatísticas.
        Cada linha = trecho + métricas agregadas do áudio completo
        
        Args:
            file_name: nome do arquivo de áudio
            segments: lista de segmentos do Whisper
            duracao_total: duração total em segundos
            
        Returns:
            Path do arquivo CSV gerado
        """
        logger.info(f"Gerando CSV consolidado para: {file_name}")

        # Montar DataFrame de trechos
        rows = []
        total_palavras = 0
        positivas, negativas, neutras = 0, 0, 0
        total_palavras_magicas = 0

        for seg in segments:
            timestamp_inicio = self._format_time(seg.get("start", 0))
            timestamp_fim = self._format_time(seg.get("end", 0))
            timestamp = f"{timestamp_inicio} - {timestamp_fim}"
            
            texto = seg.get("text", "").strip()
            qtd_palavras = len(texto.split())
            total_palavras += qtd_palavras

            # Conta palavras mágicas no trecho
            palavras_magicas_trecho = self._contar_palavras_magicas_absoluto(texto)
            total_palavras_magicas += palavras_magicas_trecho

            # Análise de sentimento com TextBlob
            sentimento = self._analisar_sentimento(texto)
            
            if sentimento == "Positivo":
                positivas += 1
            elif sentimento == "Negativo":
                negativas += 1
            else:
                neutras += 1

            rows.append({
                "arquivo": Path(file_name).name,
                "timestamp": timestamp,
                "transcricao": texto,
                "sentimento": sentimento,
                "qtd_palavras": qtd_palavras,
            })

        # Calcular estatísticas agregadas
        total_trechos = len(segments)
        pct_positivas = round((positivas / total_trechos * 100), 2) if total_trechos > 0 else 0
        pct_negativas = round((negativas / total_trechos * 100), 2) if total_trechos > 0 else 0
        pct_neutras = round((neutras / total_trechos * 100), 2) if total_trechos > 0 else 0
        pct_palavras_magicas = round((total_palavras_magicas / total_palavras * 100), 2) if total_palavras > 0 else 0
        palavras_por_minuto = round(total_palavras / (duracao_total / 60), 2) if duracao_total > 0 else 0

        # Adicionar colunas agregadas em cada linha
        for row in rows:
            row["duracao_total_seg"] = round(duracao_total, 2)
            row["duracao_total_fmt"] = self._format_time(duracao_total)
            row["total_palavras"] = total_palavras
            row["palavras_por_minuto"] = palavras_por_minuto
            row["total_trechos"] = total_trechos
            row["qtd_positivas"] = positivas
            row["qtd_negativas"] = negativas
            row["qtd_neutras"] = neutras
            row["%_positivas"] = pct_positivas
            row["%_negativas"] = pct_negativas
            row["%_neutras"] = pct_neutras
            row["palavras_magicas"] = total_palavras_magicas
            row["%_palavras_magicas"] = pct_palavras_magicas

        # Criar DataFrame final com colunas ordenadas
        df = pd.DataFrame(rows, columns=[
            "arquivo",
            "timestamp",
            "transcricao",
            "sentimento",
            "qtd_palavras",
            "duracao_total_seg",
            "duracao_total_fmt",
            "total_palavras",
            "palavras_por_minuto",
            "total_trechos",
            "qtd_positivas",
            "qtd_negativas",
            "qtd_neutras",
            "%_positivas",
            "%_negativas",
            "%_neutras",
            "palavras_magicas",
            "%_palavras_magicas"
        ])

        # Nome do arquivo de saída no formato WiseT-dia-mes-ano
        timestamp = datetime.now().strftime("%d-%m-%Y_%H%M%S")
        audio_hash = uuid.uuid4().hex[:6]
        output_file = self.output_dir / f"WiseT-{timestamp}_{audio_hash}.csv"
        
        df.to_csv(output_file, index=False, encoding="utf-8-sig")

        logger.info(f"CSV consolidado salvo em: {output_file}")
        return output_file

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Converte segundos em formato mm:ss."""
        m, s = divmod(int(seconds), 60)
        return f"{m:02d}:{s:02d}"

    def _analisar_sentimento(self, texto: str) -> str:
        """Analisa sentimento usando TextBlob + palavras-chave."""
        try:
            # TextBlob para análise básica
            blob = TextBlob(texto)
            polarity = blob.sentiment.polarity
            
            # Palavras-chave para reforçar a análise
            texto_lower = texto.lower()
            palavras_positivas = ["bom", "ótimo", "excelente", "obrigado", "obrigada", 
                                 "perfeito", "maravilhoso", "satisfeito", "feliz"]
            palavras_negativas = ["ruim", "péssimo", "problema", "reclamação", "insatisfeito",
                                 "horrível", "terrível", "decepcionado", "erro"]
            
            tem_positivas = any(w in texto_lower for w in palavras_positivas)
            tem_negativas = any(w in texto_lower for w in palavras_negativas)
            
            # Combinar análise do TextBlob com palavras-chave
            if tem_positivas or polarity > 0.15:
                return "Positivo"
            elif tem_negativas or polarity < -0.15:
                return "Negativo"
            else:
                return "Neutro"
                
        except Exception as e:
            logger.warning(f"Erro ao analisar sentimento: {e}")
            return "Neutro"

    def _contar_palavras_magicas_absoluto(self, texto: str) -> int:
        """Conta número absoluto de palavras mágicas no texto."""
        palavras_magicas = [
            "obrigado", "obrigada", "por favor", "gentileza",
            "desculpe", "desculpa", "agradeço", "perdão"
        ]
        count = sum(texto.lower().count(p) for p in palavras_magicas)
        return count

    def processar_lote(self, resultados: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """
        Processa múltiplos áudios e retorna lista de caminhos dos CSVs consolidados.

        Args:
            resultados: lista de dicts com 'audio_id', 'segments', 'duration'

        Returns:
            lista de dicts: [{"audio_id": id, "csv_path": path}]
        """
        arquivos_gerados = []

        for res in resultados:
            try:
                csv_path = self.save_transcriptions(
                    file_name=res['audio_id'],
                    segments=res['segments'],
                    duracao_total=res['duration']
                )
                arquivos_gerados.append({
                    "audio_id": res['audio_id'],
                    "csv_path": str(csv_path)
                })
            except Exception as e:
                logger.error(f"Erro ao processar {res.get('audio_id')}: {e}")

        return arquivos_gerados