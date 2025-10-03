# WiseT - Call Center Audio Transcription and Analysis

## Visão Geral

O WiseT é uma solução de transcrição e análise inteligente de áudios de call centers, voltada para gerar insights automatizados sobre a experiência do cliente. A aplicação transforma conversas de atendimento em relatórios estruturados e dashboards interativos, ajudando empresas a identificar níveis de satisfação, gargalos de atendimento e pontos de melhoria.

## Objetivos do Projeto

- Automatizar a transcrição de áudios de call centers com alta precisão
- Analisar sentimentos e intenções dos clientes (satisfeito, neutro, insatisfeito)
- Gerar dashboards de insights, prontos para uso em BI
- Fornecer uma aplicação web em Flask para upload em lote (ex.: 80 áudios)
- Criar notebooks de análise exploratória para estudos avançados (linguística, NLP, tendências)
- Estruturar o projeto de forma profissional, com documentação, licença e organização modular

## Arquitetura do Pipeline

### Ingestão de Áudio
- Upload de múltiplos arquivos (WAV, MP3, M4A, OGG, FLAC)
- Conversão automática para WAV PCM 16kHz mono (compatível com Whisper)

### Transcrição
- Uso do OpenAI Whisper (via openai-whisper + PyTorch)
- Segmentação de trechos longos em chunks de 1 minuto (otimização de memória)

### ETL e Processamento
- Limpeza e organização dos textos
- Extração de métricas: duração, palavras por minuto, termos-chave
- Análise de sentimento (positivo, neutro, negativo)
- Identificação de tópicos/reclamações

### Armazenamento
- Exportação em CSV (para BI)
- Possível integração futura com banco de dados relacional (MySQL/Postgres)

## Tecnologias

### Back-end / Processamento
- **Python 3.11+**
- **Flask**  Web API + Interface Upload
- **Whisper (OpenAI)**  Transcrição
- **PyTorch**  suporte ao Whisper
- **PyDub + FFmpeg**  conversão e normalização de áudios
- **NLTK / spaCy**  processamento de linguagem
- **scikit-learn**  análises de sentimento / clustering

### ETL & Dados
- **Pandas**  manipulação tabular
- **NumPy**  cálculos numéricos
- **Regex**  limpeza de texto

### Visualização
- **Power BI / Tableau / Google Data Studio**  dashboards
- **Matplotlib / Seaborn**  gráficos exploratórios em notebooks

## Estrutura de Diretórios

`
WiseT/
 src/                  # Código-fonte principal
    ingestion.py      # Ingestão e conversão de áudios
    transcription.py  # Transcrição Whisper
    etl.py            # Processamento e métricas
    insights.py       # Análises e estatísticas
    app.py            # Flask app
    utils.py          # Funções auxiliares
 data/                 # Áudios de exemplo / CSVs
 dashboards/           # Power BI / Tableau
 notebooks/            # Exploração Jupyter
 tests/                # Testes unitários
 uploads/              # Upload temporário
 requirements.txt
 README.md
 LICENSE
 .gitignore
`

## Instalação

### Pré-requisitos
- Python 3.11 ou superior
- FFmpeg instalado no sistema
- Pelo menos 4GB de RAM disponível

### Instalação das Dependências
`ash
# Criar ambiente virtual
python -m venv venv

# Ativar ambiente virtual (Windows)
venv\Scripts\activate

# Instalar dependências
pip install -r requirements.txt
`

### Configuração
1. Certifique-se de que o FFmpeg está instalado e acessível
2. Para melhor qualidade de transcrição, use modelos maiores do Whisper (medium/large)

## Uso

### Interface Web (Flask)
`ash
cd src
python app.py
`

Acesse http://localhost:5000 para usar a interface web.

### Uso Programático

`python
from ingestion import AudioIngestion
from transcription import AudioTranscription
from etl import DataETL
from insights import InsightGenerator

# 1. Processar arquivos de áudio
ingestion = AudioIngestion()
processed_files = ingestion.process_multiple_files(['audio1.wav', 'audio2.mp3'])

# 2. Transcrever
transcriber = AudioTranscription(model_size='base')
transcriptions = transcriber.transcribe_multiple_files(processed_files)

# 3. ETL dos dados
etl = DataETL()
df = etl.process_transcriptions(transcriptions)

# 4. Gerar insights
insights_generator = InsightGenerator()
insights = insights_generator.analyze_calls(df)

# 5. Exportar resultados
etl.export_to_csv(df, 'resultados.csv')
`

## Roadmap

## 🚀 Roadmap do WiseT

### ✅ MVP (já entregue)
- [x] Estruturar repositório com README + LICENSE
- [x] Implementar pipeline básico (upload → conversão → transcrição → CSV)
- [x] Adicionar análise de sentimento + métricas
- [x] Criar dashboard inicial em BI (Power BI / Flask UI)
- [x] Expandir para múltiplos áudios + exportações consolidadas

### 🔜 Próximos Passos (curto prazo)
- [ ] Integração com banco de dados (MySQL/Postgres) para persistência
- [ ] Implementação de cache Redis para otimizar processamento recorrente
- [ ] API REST completa para integração com outras aplicações
- [ ] Exportação para formatos adicionais (XLSX, JSON, DB relacional)

### 🌐 Escalabilidade (médio prazo)
- [ ] Suporte a processamento distribuído (fila com Celery + RabbitMQ/Kafka)
- [ ] Deploy em cloud (GCP/AWS/Azure) com autoscaling
- [ ] Autenticação e multiusuário (dashboard seguro por login)
- [ ] Painel administrativo com estatísticas globais

### 🎯 Diferenciais (longo prazo)
- [ ] Análise de tópicos/reclamações via NLP (detecção de intenções)
- [ ] Identificação automática de interrupções/silêncios no atendimento
- [ ] Benchmark de atendentes (tempo de resposta, taxa de satisfação)
- [ ] Integração nativa com CRMs (Zendesk, Salesforce)
- [ ] BI interativo em tempo real (dashboard live streaming)


## Contribuição

1. Fork o projeto
2. Crie uma branch para sua feature (git checkout -b feature/AmazingFeature)
3. Commit suas mudanças (git commit -m 'Add some AmazingFeature')
4. Push para a branch (git push origin feature/AmazingFeature)
5. Abra um Pull Request

## Licença

Este projeto está licenciado sob a Licença MIT - veja o arquivo [LICENSE](LICENSE) para detalhes.

## Suporte

Para suporte e dúvidas, entre em contato através dos canais:

**WiseT Team** 
- Email: leonepinto43@gmail.com
- GitHub: https://github.com/Brnuclear123
- LinkedIn: linkedin.com/in/leone-silva-447261388