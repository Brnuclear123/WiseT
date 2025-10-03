"""
Aplicação Flask para o WiseT.
Interface Web para:
- Upload de múltiplos arquivos de áudio
- Exibição da transcrição e análises básicas
- Download dos CSVs consolidados
- Dashboard BI com gráficos
"""

from __future__ import annotations
from flask import Flask, request, jsonify, send_file, render_template_string
from pathlib import Path
import time
import logging
import uuid
import json

from .utils import setup_logging, ensure_dirs, allowed_file, UPLOADS_DIR, DATA_DIR
from .ingestion import AudioIngestion
from .transcription import AudioTranscription
from .etl import DataETL
from .insights import InsightGenerator
from .bi import load_kpis_and_charts

setup_logging(logging.INFO)
logger = logging.getLogger("wiset.app")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1GB
ensure_dirs()

INGEST = AudioIngestion()
TRANS = AudioTranscription()
ETL = DataETL()
INSIGHTS = InsightGenerator()

INDEX_HTML = """
<!doctype html>
<html lang="pt-BR">
  <head>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>WiseT — Transcrição & Insights</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
  </head>
  <body>
    <div class="container">
      <header>
        <h1>🎙️ WiseT</h1>
        <p>Transcrição Inteligente & Análise de Insights</p>
        <a href="/bi" class="btn-bi">📊 Ver Dashboard BI</a>
      </header>

      <div class="card upload-section">
        <h2>Upload de Áudios</h2>
        <form method="POST" enctype="multipart/form-data">
          <p>Selecione um ou mais arquivos de áudio para transcrever</p>
          <div class="file-input-wrapper">
            <input name="files" type="file" multiple accept="audio/*,video/*" />
          </div>
          <button type="submit" class="btn">🚀 Processar Áudios</button>
          <p class="info-text">
            📋 <strong>Formatos aceitos:</strong> WAV, MP3, M4A, OGG, FLAC, MP4, AAC, WMA, WebM<br>
            💡 <strong>Cada áudio gera 1 CSV consolidado</strong> com trechos + estatísticas agregadas
          </p>
        </form>
      </div>

      {% if arquivos %}
      <div class="card results fade-in">
        <h2>✅ Processamento Concluído</h2>
        
        <div class="result-info">
          <span class="result-label">📁 Total de arquivos processados:</span>
          <span class="result-value"><strong>{{ arquivos|length }}</strong></span>
        </div>

        <h3>📥 Downloads Disponíveis</h3>
        
        <div class="download-list">
        {% for item in arquivos %}
          <div class="download-item">
            <div class="file-info">
              <span class="file-icon">🎵</span>
              <div class="file-details">
                <span class="file-name">{{ item.audio_id }}</span>
                <span class="file-type">CSV Consolidado</span>
              </div>
            </div>
            <a href="/download/{{ item.csv_name }}" class="download-link">
              ⬇️ Baixar CSV
            </a>
          </div>
        {% endfor %}
        </div>

        {% if preview %}
        <div class="preview-section">
          <h4>📊 Preview (primeiras 5 linhas do primeiro arquivo)</h4>
          <pre>{{ preview }}</pre>
        </div>
        {% endif %}
      </div>
      {% endif %}

      <footer>
        <p>WiseT © 2025 — Powered by Whisper AI & Flask</p>
      </footer>
    </div>
  </body>
</html>
"""

BI_HTML = """
<!doctype html>
<html lang="pt-BR">
  <head>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>WiseT — Dashboard BI</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
      body{font-family:Arial, sans-serif; margin:0; padding:32px; background:#f5f7fa}
      .container{max-width:1200px; margin:0 auto}
      h1{color:#333; margin-bottom:8px}
      .muted{color:#666; margin-bottom:24px}
      .back-link{display:inline-block; margin-bottom:20px; color:#667eea; text-decoration:none; font-weight:600}
      .back-link:hover{text-decoration:underline}
      .kpis{display:grid;grid-template-columns:repeat(auto-fit, minmax(200px, 1fr));gap:16px;margin:24px 0}
      .kpi-card{background:white;padding:20px;border-radius:12px;box-shadow:0 2px 8px rgba(0,0,0,0.1);border-left:4px solid #667eea}
      .kpi-card b{display:block; color:#666; font-size:0.9rem; margin-bottom:8px}
      .kpi-card .value{font-size:2rem; font-weight:700; color:#333}
      .charts-grid{display:grid;grid-template-columns:1fr;gap:24px; margin-top:32px}
      @media(min-width:1000px){.charts-grid{grid-template-columns:1fr 1fr}}
      .chart-card{background:white;padding:24px;border-radius:12px;box-shadow:0 2px 8px rgba(0,0,0,0.1)}
      .chart-card h2{margin:0 0 16px 0; font-size:1.2rem; color:#333}
      .chart-container{height:360px}
    </style>
  </head>
  <body>
    <div class="container">
      <a href="/" class="back-link">← Voltar para Upload</a>
      <h1>📊 Dashboard BI — WiseT</h1>
      <p class="muted">Análise consolidada de todos os áudios processados</p>

      <div class="kpis">
        <div class="kpi-card">
          <b>📁 Áudios Processados</b>
          <div class="value">{{k.qtd_arquivos}}</div>
        </div>
        <div class="kpi-card">
          <b>📝 Trechos Totais</b>
          <div class="value">{{k.trechos}}</div>
        </div>
        <div class="kpi-card">
          <b>⏱️ Tempo Total (horas)</b>
          <div class="value">{{k.duracao_total_horas}}</div>
        </div>
        <div class="kpi-card">
          <b>💬 Palavras Totais</b>
          <div class="value">{{k.total_palavras | int}}</div>
        </div>
        <div class="kpi-card">
          <b>😊 % Positivas</b>
          <div class="value">{{k.pct_positivas}}%</div>
        </div>
        <div class="kpi-card">
          <b>😟 % Negativas</b>
          <div class="value">{{k.pct_negativas}}%</div>
        </div>
        <div class="kpi-card">
          <b>⚡ WPM Médio</b>
          <div class="value">{{k.wpm_medio}}</div>
        </div>
      </div>

      <div class="charts-grid">
        <div class="chart-card">
          <h2>Trechos por Sentimento</h2>
          <div id="bySentiment" class="chart-container"></div>
        </div>
        <div class="chart-card">
          <h2>% Positivo / Negativo por Arquivo</h2>
          <div id="sentByFile" class="chart-container"></div>
        </div>
        <div class="chart-card" style="grid-column: span 2">
          <h2>Palavras por Minuto (WPM) por Arquivo</h2>
          <div id="wpmByFile" class="chart-container"></div>
        </div>
      </div>
    </div>

    <script>
      const charts = {{ charts_json | safe }};

      // Trechos por sentimento (barras)
      const sents = charts.by_sentiment;
      Plotly.newPlot('bySentiment', [{
        x: Object.keys(sents),
        y: Object.values(sents),
        type: 'bar',
        marker: {color: ['#4CAF50', '#FFC107', '#F44336']}
      }], {margin:{t:10, b:40}});

      // % positivo/negativo por arquivo (barras agrupadas)
      const sb = charts.sentiment_by_arquivo;
      Plotly.newPlot('sentByFile', [
        {x: sb.arquivo, y: sb.pct_positivo, type:'bar', name:'% Positivo', marker:{color:'#4CAF50'}},
        {x: sb.arquivo, y: sb.pct_negativo, type:'bar', name:'% Negativo', marker:{color:'#F44336'}}
      ], {barmode:'group', margin:{t:10, b:80}, xaxis:{tickangle:-45}});

      // WPM por arquivo
      const wpm = charts.wpm_by_arquivo;
      Plotly.newPlot('wpmByFile', [{
        x: wpm.arquivo,
        y: wpm.wpm,
        type: 'bar',
        marker: {color: '#667eea'}
      }], {margin:{t:10, b:80}, xaxis:{tickangle:-45}});
    </script>
  </body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template_string(INDEX_HTML)

    # POST — processar uploads
    files = request.files.getlist("files")
    if not files:
        return render_template_string(INDEX_HTML, arquivos=None)

    resultados = []

    for f in files:
        if not f or not f.filename:
            continue
        if not allowed_file(f.filename):
            logger.warning("Arquivo ignorado (extensão não permitida): %s", f.filename)
            continue

        try:
            # 1) salvar & converter
            logger.info(f"Processando arquivo: {f.filename}")
            saved = INGEST.save_upload(f)
            wav = INGEST.convert_to_wav(saved)
            duration = INGEST.duration_seconds(wav)

            # 2) transcrever
            result = TRANS.transcribe_file(wav)
            segments = result["segments"]

            # 3) preparar para ETL
            base_name = Path(f.filename).stem
            audio_id = f"Audio_{uuid.uuid4().hex[:8]}_{base_name}"
            
            resultados.append({
                "audio_id": audio_id,
                "segments": segments,
                "duration": duration,
                "filename": f.filename
            })

        except Exception as e:
            logger.exception("Falha ao processar %s", f.filename)

    # 4) ETL → CSVs consolidados
    arquivos = []
    if resultados:
        arquivos_gerados = ETL.processar_lote(resultados)
        
        for item in arquivos_gerados:
            arquivos.append({
                "audio_id": item["audio_id"],
                "csv_name": Path(item["csv_path"]).name
            })

    # 5) Gerar preview do primeiro arquivo
    preview = None
    if arquivos:
        try:
            import pandas as pd
            primeiro = DATA_DIR / arquivos[0]["csv_name"]
            df_preview = pd.read_csv(primeiro)
            # Mostrar apenas algumas colunas para o preview
            colunas_preview = ["timestamp", "transcricao", "sentimento", "qtd_palavras", "%_positivas"]
            df_preview_small = df_preview[colunas_preview].head(5)
            preview = df_preview_small.to_string(index=False)
        except Exception as e:
            logger.warning(f"Não foi possível gerar preview: {e}")

    return render_template_string(INDEX_HTML, arquivos=arquivos, preview=preview)

@app.route("/bi")
def bi():
    """Dashboard BI com KPIs e gráficos."""
    kpis, charts = load_kpis_and_charts(DATA_DIR)
    return render_template_string(BI_HTML, k=kpis, charts_json=json.dumps(charts))

@app.route("/download/<csv_name>", methods=["GET"])
def download(csv_name: str):
    path = DATA_DIR / csv_name
    if not path.exists():
        return jsonify({"error": "Arquivo não encontrado"}), 404
    return send_file(path, as_attachment=True, download_name=csv_name)

@app.route("/status", methods=["GET"])
def status():
    """Endpoint de status da aplicação."""
    import sys
    return jsonify({
        "status": "online",
        "upload_folder": str(UPLOADS_DIR),
        "data_folder": str(DATA_DIR),
        "python_version": sys.version,
        "whisper_model": TRANS.model_name
    })

def main():
    app.run(host="0.0.0.0", port=5000, debug=True)

if __name__ == "__main__":
    main()
