"""
Alerta no celular quando a volatilidade de um ativo muda de nível (baixa, média, alta).
Roda sozinho no GitHub Actions, a cada hora, e envia a mensagem pelo ntfy.sh (gratuito).
Teste: python alertar.py --teste   (precisa da variável NTFY_TOPIC)
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests

import radar_core as rc

CONFIG = Path(__file__).resolve().parent / "alertas_config.json"   # lista de ativos vigiados
ESTADO = rc.PASTA / "alertas_estado.json"                          # último nível conhecido de cada ativo
CONFIRMACOES = 2     # verificações seguidas (1 por hora) para confirmar uma mudança e evitar alarme falso
ESPERA_H = 6         # horas mínimas entre dois avisos de "melhora" do mesmo ativo
EMOJI = {"baixa": "🟢", "média": "🟠", "alta": "🔴"}


def enviar(topico, titulo, texto, prioridade="default", tag="chart_with_upwards_trend"):
    r = requests.post(f"https://ntfy.sh/{topico}", data=texto.encode("utf-8"),
                      headers={"Title": titulo, "Priority": prioridade, "Tags": tag}, timeout=20)
    r.raise_for_status()


def main(teste=False):
    topico = os.environ.get("NTFY_TOPIC", "").strip()
    if not topico:
        raise SystemExit("Falta o segredo NTFY_TOPIC (GitHub > Settings > Secrets and variables > Actions).")
    if teste:
        enviar(topico, "Radar: teste", "Teste do alerta do Radar. Se você viu esta mensagem, está funcionando.")
        print("Mensagem de teste enviada.")
        return

    ativos = json.loads(CONFIG.read_text(encoding="utf-8"))["ativos"]
    estado = json.loads(ESTADO.read_text(encoding="utf-8")) if ESTADO.exists() else {}
    agora = pd.Timestamp.now(tz="UTC")

    for symbol in ativos:
        try:
            r = rc.volatilidade_resumo(symbol)
        except Exception as erro:            # falha de rede: tenta de novo na próxima hora
            print(f"{symbol}: falhou ({erro})")
            continue
        if not r:
            print(f"{symbol}: histórico curto demais")
            continue
        nivel, e = r["nivel"], estado.get(symbol)
        if e is None:                         # primeira leitura: só guarda, sem avisar
            estado[symbol] = {"nivel": nivel, "candidato": None, "contagem": 0, "ultimo_alerta": None}
            print(f"{symbol}: primeira leitura, nível {nivel}")
            continue
        if nivel == e["nivel"]:
            e["candidato"], e["contagem"] = None, 0
            continue

        # o nível mudou: só vale depois de CONFIRMACOES verificações seguidas
        if e["candidato"] == nivel:
            e["contagem"] += 1
        else:
            e["candidato"], e["contagem"] = nivel, 1
        if e["contagem"] < CONFIRMACOES:
            continue

        anterior = e["nivel"]
        e["nivel"], e["candidato"], e["contagem"] = nivel, None, 0
        espera_ok = e["ultimo_alerta"] is None or agora - pd.Timestamp(e["ultimo_alerta"]) >= pd.Timedelta(hours=ESPERA_H)
        if nivel == "alta" or espera_ok:      # avisos de "alta" nunca são segurados
            sigla = symbol[:-4]
            texto = (f"{EMOJI[nivel]} {sigla}: volatilidade foi de {anterior} para {nivel.upper()} "
                     f"({r['Volatilidade (% por hora)']:.2f}% por hora, {r['x o normal']:.1f}x o normal do último ano). "
                     "Contexto de risco, não recomendação de investimento.")
            enviar(topico, f"Radar: {sigla} volatilidade {nivel}", texto,
                   prioridade="high" if nivel == "alta" else "default",
                   tag="rotating_light" if nivel == "alta" else "chart_with_upwards_trend")
            e["ultimo_alerta"] = agora.isoformat()
            print(f"{symbol}: alerta enviado ({anterior} -> {nivel})")

    rc.PASTA.mkdir(exist_ok=True)
    ESTADO.write_text(json.dumps(estado, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(teste="--teste" in sys.argv)
