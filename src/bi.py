"""
Módulo de Business Intelligence do WiseT
Carrega CSVs consolidados, calcula KPIs e prepara dados para gráficos
"""

from __future__ import annotations
from pathlib import Path
import logging
import pandas as pd
from typing import Tuple

logger = logging.getLogger("wiset.bi")

CONSOLIDATED_GLOB = "WiseT-*.csv"  # ex: WiseT-02-10-2025_abc123.csv


def _parse_mmss_to_minutes(mmss: str) -> float:
    """Converte formato mm:ss para minutos decimais."""
    if not isinstance(mmss, str) or ":" not in mmss:
        return 0.0
    try:
        parts = mmss.split(":")
        m, s = int(parts[0]), int(parts[1])
        return m + s / 60.0
    except (ValueError, IndexError):
        return 0.0


def load_all_consolidated(data_dir: str | Path) -> pd.DataFrame:
    """Carrega todos os CSVs consolidados da pasta data."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob(CONSOLIDATED_GLOB))
    
    if not files:
        logger.warning("Nenhum CSV consolidado encontrado em %s", data_dir)
        return pd.DataFrame()
    
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            # Normaliza nomes das colunas
            expected_cols = {
                "arquivo", "timestamp", "transcricao", "sentimento", "qtd_palavras",
                "duracao_total_fmt", "total_palavras", "%_positivas", "%_negativas"
            }
            missing = expected_cols - set(df.columns)
            if missing:
                logger.warning("Arquivo %s faltando colunas: %s", f.name, missing)
            
            df["fonte_csv"] = f.name
            dfs.append(df)
        except Exception as e:
            logger.exception("Falha ao ler %s: %s", f, e)
    
    if not dfs:
        return pd.DataFrame()
    
    out = pd.concat(dfs, ignore_index=True)
    
    # Converter duração para minutos
    out["duracao_min"] = out["duracao_total_fmt"].fillna("").apply(_parse_mmss_to_minutes)
    
    # Normalizar sentimento para minúsculas
    out["sentimento"] = out["sentimento"].str.lower()
    
    return out


def build_kpis(df: pd.DataFrame) -> dict:
    """Calcula KPIs agregados do dataset."""
    if df.empty:
        return {
            "qtd_arquivos": 0,
            "trechos": 0,
            "positivas": 0,
            "neutras": 0,
            "negativas": 0,
            "pct_positivas": 0.0,
            "pct_negativas": 0.0,
            "total_palavras": 0,
            "wpm_medio": 0.0,
            "duracao_total_horas": 0.0
        }

    # Nível de trecho
    trechos = len(df)
    pos = (df["sentimento"] == "positivo").sum()
    neg = (df["sentimento"] == "negativo").sum()
    neu = (df["sentimento"] == "neutro").sum()

    pct_pos = round(100 * pos / trechos, 2) if trechos else 0.0
    pct_neg = round(100 * neg / trechos, 2) if trechos else 0.0

    # Nível de áudio (por arquivo)
    # total_palavras e duracao_min se repetem por linha → pegar 1 por arquivo
    audio_stats = (
        df.groupby("arquivo")[["total_palavras", "duracao_min"]]
        .max(numeric_only=True)
        .reset_index()
    )
    
    audio_stats["wpm"] = audio_stats.apply(
        lambda r: (r["total_palavras"] / r["duracao_min"]) if r["duracao_min"] > 0 else 0.0,
        axis=1
    )
    
    wpm_medio = round(audio_stats["wpm"].mean(), 2) if len(audio_stats) else 0.0
    duracao_total_horas = round(audio_stats["duracao_min"].sum() / 60.0, 2)
    total_palavras = int(audio_stats["total_palavras"].sum())

    return {
        "qtd_arquivos": int(audio_stats["arquivo"].nunique()),
        "trechos": trechos,
        "positivas": int(pos),
        "neutras": int(neu),
        "negativas": int(neg),
        "pct_positivas": pct_pos,
        "pct_negativas": pct_neg,
        "total_palavras": total_palavras,
        "wpm_medio": wpm_medio,
        "duracao_total_horas": duracao_total_horas,
    }


def charts_data(df: pd.DataFrame) -> dict:
    """Prepara dados em JSON para gráficos no front com Plotly.js."""
    if df.empty:
        return {
            "by_sentiment": {},
            "sentiment_by_arquivo": {},
            "wpm_by_arquivo": {}
        }

    # Barras simples por sentimento (contagem de trechos)
    by_sentiment = (
        df.groupby("sentimento")["transcricao"]
        .count()
        .reindex(["positivo", "neutro", "negativo"])
        .fillna(0)
        .astype(int)
        .to_dict()
    )

    # Percentual por arquivo (com base em trechos)
    sb = (
        df.pivot_table(
            index="arquivo",
            columns="sentimento",
            values="transcricao",
            aggfunc="count",
            fill_value=0
        )
        .reindex(columns=["positivo", "neutro", "negativo"])
        .reset_index()
    )
    
    sb["total"] = sb[["positivo", "neutro", "negativo"]].sum(axis=1).replace(0, 1)
    
    for col in ["positivo", "negativo"]:
        sb[f"pct_{col}"] = (sb[col] / sb["total"] * 100).round(2)
    
    sentiment_by_arquivo = {
        "arquivo": sb["arquivo"].tolist(),
        "pct_positivo": sb["pct_positivo"].tolist(),
        "pct_negativo": sb["pct_negativo"].tolist()
    }

    # WPM por arquivo (de stats de áudio)
    audio_stats = (
        df.groupby("arquivo")[["total_palavras", "duracao_min"]]
        .max(numeric_only=True)
        .reset_index()
    )
    
    audio_stats["wpm"] = audio_stats.apply(
        lambda r: (r["total_palavras"] / r["duracao_min"]) if r["duracao_min"] > 0 else 0.0,
        axis=1
    )
    
    wpm_by_arquivo = {
        "arquivo": audio_stats["arquivo"].tolist(),
        "wpm": audio_stats["wpm"].round(2).tolist()
    }

    return {
        "by_sentiment": by_sentiment,
        "sentiment_by_arquivo": sentiment_by_arquivo,
        "wpm_by_arquivo": wpm_by_arquivo
    }


def load_kpis_and_charts(data_dir: str | Path) -> Tuple[dict, dict]:
    """Carrega CSVs e retorna KPIs + dados para gráficos."""
    df = load_all_consolidated(data_dir)
    kpis = build_kpis(df)
    charts = charts_data(df)
    return kpis, charts 