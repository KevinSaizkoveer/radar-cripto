"""
Resumo diário no celular (via ntfy.sh): pulso do mercado, seus ativos e andamento do placar ao vivo.
Roda sozinho no GitHub Actions, todo dia às 08h de Brasília. Teste: python resumo_diario.py (precisa de NTFY_TOPIC).
"""
import json
import os

import pandas as pd

import radar_core as rc
from alertar import CONFIG, EMOJI, enviar


def num(v, casas=1):
    """Número no padrão brasileiro (vírgula nos decimais)."""
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def linha_ativo(symbol):
    """Uma linha de resumo do ativo: nível de volatilidade, 'x o normal' e variação em 24h."""
    df = rc.baixar_recentes(symbol)
    r = rc.resumo_vol_df(df)
    if not r:
        return None
    c = df["close"]
    var24 = (c.iloc[-1] / c.iloc[-25] - 1) * 100 if len(c) > 25 else None
    extra = f", {'+' if var24 >= 0 else ''}{num(var24)}% em 24h" if var24 is not None else ""
    return f"{EMOJI[r['nivel']]} {symbol[:-4]}: {r['nivel']} ({num(r['x o normal'])}x o normal{extra})"


def andamento_placar():
    """Quantas leituras independentes de 24h o placar ao vivo já tem (meta: rc.META_INDEPENDENTES)."""
    arq = rc.PASTA / "placar_ao_vivo.csv"
    if not arq.exists():
        return None
    live = pd.read_csv(arq)
    if "symbol" not in live.columns:
        live.insert(1, "symbol", "BTCUSDT")
    live["symbol"] = live["symbol"].fillna("BTCUSDT")
    live["data"] = pd.to_datetime(live["data"], utc=True)
    partes = []
    for s in ("BTCUSDT", "ETHUSDT"):
        g = live[(live["symbol"] == s)].dropna(subset=["amp_real_24h"])
        if len(live[live["symbol"] == s]):
            partes.append(f"{s[:-4]} {len(rc.amostra_independente(g, 24)) if len(g) else 0}")
    if not partes:
        return None
    texto = f"Placar ao vivo (leituras independentes em 24h, meta {rc.META_INDEPENDENTES}): " + " · ".join(partes)
    atraso_h = (pd.Timestamp.now(tz="UTC") - live["data"].max()).total_seconds() / 3600
    if atraso_h > 13:
        texto += f"\n⚠️ O registro do placar parece parado: a última leitura foi há {atraso_h:.0f} horas. Veja a aba Actions do GitHub."
    return texto


def montar_mensagem():
    blocos = []
    try:
        tabela, _ = rc.varredura(30)
    except Exception as erro:
        print(f"varredura falhou ({erro})")
        tabela = pd.DataFrame()
    if not tabela.empty:
        parte_alta = float((tabela["nivel"] == "alta").mean() * 100)
        clima = " Mercado mais agitado que o normal." if parte_alta >= 50 else (
            " Mercado mais calmo que o normal." if parte_alta <= 15 else "")
        mais = ", ".join(f"{a} {num(x)}x" for a, x in zip(tabela["Ativo"].head(5), tabela["x o normal"].head(5)))
        blocos.append(f"📊 Mercado ({len(tabela)} maiores): {num(parte_alta, 0)}% em volatilidade alta "
                      f"(num dia típico, perto de 33%).{clima}\nMais agitados: {mais}")

    linhas = []
    for symbol in json.loads(CONFIG.read_text(encoding="utf-8"))["ativos"]:
        try:
            linha = linha_ativo(symbol)
        except Exception as erro:
            print(f"{symbol}: falhou ({erro})")
            continue
        if linha:
            linhas.append(linha)
    if linhas:
        blocos.append("⭐ Seus ativos\n" + "\n".join(linhas))

    placar = andamento_placar()
    if placar:
        blocos.append(placar)
    if not blocos:
        return None
    blocos.append("Contexto de risco, não recomendação de investimento.")
    return "\n\n".join(blocos)


def main():
    topico = os.environ.get("NTFY_TOPIC", "").strip()
    if not topico:
        raise SystemExit("Falta o segredo NTFY_TOPIC (GitHub > Settings > Secrets and variables > Actions).")
    texto = montar_mensagem()
    if not texto:
        raise SystemExit("Não consegui montar o resumo (sem dados).")
    enviar(topico, "Radar: resumo do dia", texto, tag="bar_chart")
    print("Resumo enviado.")
    print(texto)


if __name__ == "__main__":
    main()
