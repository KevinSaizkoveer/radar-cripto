"""
Registra a leitura atual do Radar (BTC e ETH) e confere as leituras antigas (placar ao vivo).
Roda sozinho no GitHub Actions, a cada 6 horas. Para testar no computador: python registrar.py
"""
import numpy as np
import pandas as pd

import radar_core as rc

ARQ = rc.PASTA / "placar_ao_vivo.csv"
SIMBOLOS = ["BTCUSDT", "ETHUSDT"]
NIVEL_ATR = {"baixa": "baixo", "média": "médio", "alta": "alto"}   # mesmos rótulos do Radar


def ler_placar():
    """Lê o arquivo do placar. Arquivos antigos (só BTC, sem coluna 'symbol') são adaptados."""
    if not ARQ.exists():
        return None
    live = pd.read_csv(ARQ)
    if "symbol" not in live.columns:
        live.insert(1, "symbol", "BTCUSDT")
    live["symbol"] = live["symbol"].fillna("BTCUSDT")
    live["data"] = pd.to_datetime(live["data"], utc=True)
    return live


def processar(symbol, live, df=None):
    """Registra a leitura de agora do ativo e confere as leituras antigas dele. Devolve o placar atualizado."""
    if df is None:
        df, aviso = rc.carregar_ou_atualizar(symbol)
        if aviso:
            raise RuntimeError(aviso)          # não registra leitura com dados velhos
    feats = rc.calcular_features(df)
    res = rc.analisar(df, feats, k=50, mesmo_regime=True)

    arq_bt = rc.PASTA / f"{symbol}_backtest.csv"
    bt = pd.read_csv(arq_bt, parse_dates=["data"]) if arq_bt.exists() else None

    # 1) A leitura de agora
    momento = feats.index[-1]
    linha = {"data": momento, "symbol": symbol, "preco": float(df["close"].iloc[-1]), "regime": res["regime"],
             "atr_rel": float(feats["atr_rel"].iloc[-1]),
             "nivel_atr": NIVEL_ATR[rc.nivel_volatilidade(feats, bt)[0]] if bt is not None else np.nan}
    for nome in rc.HORIZONTES:
        linha[f"amp_radar_{nome}"] = float(res["amp"][nome])
        linha[f"nivel_radar_{nome}"] = rc.nivel_risco(res["amp"][nome], bt, nome) if bt is not None else np.nan
        linha[f"amp_real_{nome}"] = np.nan   # preenchido depois, quando o prazo vencer

    if live is None:
        live = pd.DataFrame(columns=list(linha))
    ja_existe = ((live["symbol"] == symbol) & (live["data"] == momento)).any() if len(live) else False
    if not ja_existe:
        live = pd.concat([live, pd.DataFrame([linha])], ignore_index=True)
        live["data"] = pd.to_datetime(live["data"], utc=True)

    # 2) Confere as leituras antigas deste ativo cujo prazo já venceu
    c = df["close"]
    conferidas = 0
    for i, row in live[live["symbol"] == symbol].iterrows():
        t = row["data"]
        for nome, h in rc.HORIZONTES.items():
            col = f"amp_real_{nome}"
            alvo = t + pd.Timedelta(hours=h)
            if pd.isna(row[col]) and alvo in c.index and t in c.index:
                live.at[i, col] = abs(c[alvo] / c[t] - 1)
                conferidas += 1
    n = int((live["symbol"] == symbol).sum())
    print(f"{symbol}: leitura de {momento:%d/%m/%Y %H:%M} UTC registrada. {n} leituras, {conferidas} conferências novas.")
    return live


def main(simbolos=None, dfs=None):
    simbolos = simbolos or SIMBOLOS
    live = ler_placar()
    falhas = []
    for symbol in simbolos:
        try:
            live = processar(symbol, live, None if dfs is None else dfs.get(symbol))
        except Exception as erro:               # um ativo falhar não pode impedir o outro
            falhas.append(symbol)
            print(f"{symbol}: falhou ({erro})")
    if len(falhas) == len(simbolos):
        raise SystemExit("Nenhum ativo foi registrado.")
    rc.PASTA.mkdir(exist_ok=True)
    live.to_csv(ARQ, index=False)


if __name__ == "__main__":
    main()
