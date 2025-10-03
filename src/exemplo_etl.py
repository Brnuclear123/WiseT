"""
Exemplo de uso do módulo ETL com dupla saída
"""

from etl import DataETL

# Inicializar ETL
etl = DataETL(output_dir="data")

# Exemplo de dados vindos do Whisper
segments_exemplo = [
    {"start": 0.5, "end": 3.2, "text": "Olá, bom dia! Como posso ajudá-lo hoje?"},
    {"start": 3.5, "end": 7.0, "text": "Preciso de ajuda com minha conta bancária, por favor"},
    {"start": 7.2, "end": 10.0, "text": "Claro, vou verificar isso para você. Obrigado por aguardar."},
    {"start": 10.5, "end": 14.3, "text": "Encontrei sua conta. O que você gostaria de fazer?"},
]

duracao_total = 14.3  # segundos

# Processar e salvar
csv_transc, csv_stats = etl.save_transcriptions(
    audio_name="Audio_exemplo_atendimento",
    segments=segments_exemplo,
    duracao=duracao_total
)

print(f"✅ Transcrições: {csv_transc}")
print(f"✅ Estatísticas: {csv_stats}") 