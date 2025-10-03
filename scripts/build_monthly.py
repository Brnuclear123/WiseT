"""
Agregador mensal - junta todos os CSVs consolidados em um único dataset
"""

from __future__ import annotations
from pathlib import Path
import argparse
import sys

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bi import load_all_consolidated


def main():
    parser = argparse.ArgumentParser(
        description="Agrega todos os CSVs consolidados em um dataset mensal único"
    )
    parser.add_argument("--data_dir", default="data", help="Pasta com CSVs consolidados")
    parser.add_argument("--month", required=False, help="Filtrar por mês (ex: 10-2025)")
    args = parser.parse_args()

    print(f"📂 Carregando CSVs de: {args.data_dir}")
    df = load_all_consolidated(args.data_dir)
    
    if df.empty:
        print("❌ Nenhum CSV consolidado encontrado.")
        return

    # Opcional: filtrar por mês partindo do nome do arquivo fonte_csv
    if args.month:
        df = df[df["fonte_csv"].str.contains(args.month)]
        if df.empty:
            print(f"❌ Sem arquivos para o filtro {args.month}")
            return

    # Gerar arquivo mensal
    out_dir = Path(args.data_dir)
    month_label = args.month if args.month else "all"
    out_file = out_dir / f"monthly_{month_label}.csv"
    
    df.to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"✅ Gerado: {out_file}")
    print(f"📊 Total de linhas: {len(df)}")
    print(f"📁 Total de arquivos: {df['arquivo'].nunique()}")


if __name__ == "__main__":
    main() 