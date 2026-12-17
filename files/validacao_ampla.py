"""
Validação ampla: a volatilidade recente separa os dias calmos dos agitados nos 30 maiores ativos?
Baixa o histórico de cada um, roda a validação rápida (só volatilidade) e guarda o resultado em dados/validacao_ampla.csv.
Roda no GitHub Actions (na mão ou todo mês). Leva uns 10 a 20 minutos. No computador: python validacao_ampla.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import radar_core as rc

ARQ = rc.PASTA / "validacao_ampla.csv"


def validar_ativo(symbol):
    """Linha de resultado de um ativo, ou None se o histórico for curto demais."""
    df = rc.limpar(rc.baixar_candles(symbol, "1h", inicio="2018-01-01"))
    feats = rc.calcular_features(df)
    if len(feats) < rc.MIN_HORAS:
        return None
    por_vol, tabela, _ = rc.validacao_rapida(df, feats)
    linha = {"Ativo": symbol[:-4], "symbol": symbol, "Anos de histórico": round(len(df) / (24 * 365), 1),
             "Dias testados": int(tabela.loc["24h", "Dias testados"])}
    for nome in rc.HORIZONTES:
        linha[f"corr_{nome}"] = float(tabela.loc[nome, "Correlação (ATR x movimento real)"])
        baixa = por_vol.loc["baixa", nome]
        linha[f"razao_{nome}"] = float(por_vol.loc["alta", nome] / baixa) if baixa and baixa > 0 else np.nan
    return linha


def main(n=30, workers=3):
    top = rc.top_ativos(n)
    linhas, falhas = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futuros = {ex.submit(validar_ativo, t["symbol"]): t["symbol"] for t in top}
        for fut in as_completed(futuros):
            symbol = futuros[fut]
            try:
                linha = fut.result()
            except Exception as erro:
                print(f"{symbol}: falhou ({erro})")
                falhas.append(symbol)
                continue
            if linha is None:
                print(f"{symbol}: histórico curto demais")
                falhas.append(symbol)
            else:
                linhas.append(linha)
                print(f"{symbol}: ok (correlação em 24h: {linha['corr_24h']:.2f})")
    if not linhas:
        raise SystemExit("Nenhum ativo foi validado.")
    tabela = pd.DataFrame(linhas).sort_values("corr_24h", ascending=False).reset_index(drop=True)
    tabela["gerado_em"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M")
    tabela["falharam"] = ",".join(sorted(s[:-4] for s in falhas))
    rc.PASTA.mkdir(exist_ok=True)
    tabela.to_csv(ARQ, index=False)
    resumo = rc.resumo_validacao_ampla(tabela)
    print(f"\n{resumo['n']} ativos validados. Mediana da correlação em 24h: {resumo['24h']['mediana']:.2f}; "
          f"separa bem em {resumo['24h']['separa_bem']:.0f}% dos ativos.")


if __name__ == "__main__":
    main()
