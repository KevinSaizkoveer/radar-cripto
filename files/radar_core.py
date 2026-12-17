"""
Núcleo do Radar de Situações Parecidas (dados, características, Radar e avaliação).
Usado pelo app.py. Não depende do Streamlit.
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URLS = ["https://api.binance.com", "https://data-api.binance.vision"]
PASTA = Path(__file__).resolve().parent / "dados"   # pasta dados ao lado deste arquivo, onde quer que ele esteja

COLUNAS = ["ret_24h", "ret_7d", "dist_sma50", "dist_sma200", "rsi14",
           "atr_rel", "vol_rel", "dist_max90d", "dist_min90d"]
HORIZONTES = {"4h": 4, "24h": 24, "7d": 168}   # prazos analisados, em horas


# ---------------------------------------------------------------------------
# DADOS
# ---------------------------------------------------------------------------
def baixar_candles(symbol="BTCUSDT", intervalo="1h", inicio="2018-01-01"):
    """Baixa candles da Binance, 1000 por vez, até chegar em hoje."""
    ts = pd.Timestamp(inicio)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    inicio_ms = int(ts.timestamp() * 1000)
    linhas, base = [], None

    while True:
        params = {"symbol": symbol, "interval": intervalo, "startTime": inicio_ms, "limit": 1000}
        resposta = None
        for url in ([base] if base else URLS):
            try:
                r = requests.get(f"{url}/api/v3/klines", params=params, timeout=20)
                r.raise_for_status()
                resposta, base = r.json(), url
                break
            except requests.RequestException:
                continue
        if resposta is None:
            raise RuntimeError("Não consegui baixar os dados da Binance.")
        if not resposta:
            break
        linhas.extend(resposta)
        inicio_ms = resposta[-1][0] + 1
        if len(resposta) < 1000:
            break
        time.sleep(0.2)

    df = pd.DataFrame([l[:6] for l in linhas],
                      columns=["abertura_ms", "open", "high", "low", "close", "volume"]).astype(float)
    df.index = pd.to_datetime(df.pop("abertura_ms"), unit="ms", utc=True)
    df.index.name = "data"
    if intervalo == "1h":   # descarta o candle da hora atual, que ainda não fechou
        df = df[df.index + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC")]
    return df


def limpar(df):
    """Remove duplicados e ordena."""
    return df[~df.index.duplicated(keep="last")].sort_index()


def carregar_ou_atualizar(symbol="BTCUSDT", intervalo="1h"):
    """Usa o CSV salvo (se existir) e baixa só o que falta.
    Devolve (dados, aviso). O aviso só vem preenchido se a atualização falhou."""
    PASTA.mkdir(exist_ok=True)
    arquivo = PASTA / f"{symbol}_{intervalo}.csv"
    aviso = None

    if arquivo.exists():
        antigo = pd.read_csv(arquivo, index_col="data", parse_dates=True)
        try:
            novo = baixar_candles(symbol, intervalo, inicio=antigo.index[-1].isoformat())
            df = limpar(pd.concat([antigo, novo]))
        except RuntimeError:
            df = limpar(antigo)
            aviso = f"Não consegui atualizar os dados agora. Usando os dados salvos até {df.index[-1]:%d/%m/%Y %H:%M} UTC."
    else:
        df = limpar(baixar_candles(symbol, intervalo))

    try:
        df.to_csv(arquivo)
    except OSError:
        pass
    return df, aviso


def dados_demo(horas=24 * 365 * 8):
    """Dados falsos (passeio aleatório) só para testes."""
    rng = np.random.default_rng(42)
    close = 10000 * np.exp(np.cumsum(rng.normal(0, 0.006, horas)))
    abre = np.roll(close, 1)
    abre[0] = close[0]
    alta = np.maximum(close, abre) * (1 + rng.uniform(0, 0.004, horas))
    baixa = np.minimum(close, abre) * (1 - rng.uniform(0, 0.004, horas))
    idx = pd.date_range("2022-01-01", periods=horas, freq="1h", tz="UTC", name="data")
    return pd.DataFrame({"open": abre, "high": alta, "low": baixa, "close": close,
                         "volume": rng.lognormal(5, 0.5, horas)}, index=idx)


# ---------------------------------------------------------------------------
# CARACTERÍSTICAS
# ---------------------------------------------------------------------------
def rsi(close, n=14):
    delta = close.diff()
    ganho = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    perda = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + ganho / perda)


def atr(df, n=14):
    anterior = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - anterior).abs(),
                    (df["low"] - anterior).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def calcular_features(df):
    """A 'impressão digital' de cada hora. Tudo em % para comparar épocas diferentes."""
    c = df["close"]
    f = pd.DataFrame(index=df.index)
    f["ret_24h"] = c.pct_change(24)
    f["ret_7d"] = c.pct_change(24 * 7)
    f["dist_sma50"] = c / c.rolling(50).mean() - 1
    f["dist_sma200"] = c / c.rolling(200).mean() - 1
    f["rsi14"] = rsi(c)
    f["atr_rel"] = atr(df) / c
    f["vol_rel"] = df["volume"] / df["volume"].rolling(24 * 30).mean()
    f["dist_max90d"] = c / c.rolling(24 * 90).max() - 1
    f["dist_min90d"] = c / c.rolling(24 * 90).min() - 1
    dist_longa = c / c.rolling(24 * 200).mean() - 1
    regime = np.select([dist_longa > 0.05, dist_longa < -0.05], ["bull", "bear"], default="lateral")
    f["regime"] = pd.Series(regime, index=df.index).where(dist_longa.notna())
    return f.dropna()


# ---------------------------------------------------------------------------
# RADAR
# ---------------------------------------------------------------------------
def achar_casos(feats, k=50, espaco_h=24, mesmo_regime=True):
    """Os k momentos passados mais parecidos com o último momento (do mais ao menos parecido)."""
    atual = feats.iloc[-1]
    hist = feats[feats.index <= feats.index[-1] - pd.Timedelta(hours=168)]
    if mesmo_regime:
        hist = hist[hist["regime"] == atual["regime"]]
    media, desvio = feats[COLUNAS].mean(), feats[COLUNAS].std()
    z = ((hist[COLUNAS] - media) / desvio).clip(-4, 4)
    z_atual = ((atual[COLUNAS].astype(float) - media) / desvio).clip(-4, 4)
    distancia = np.sqrt(((z - z_atual) ** 2).sum(axis=1)).sort_values()

    escolhidos = []
    for t in distancia.index:
        if all(abs((t - e).total_seconds()) > espaco_h * 3600 for e in escolhidos):
            escolhidos.append(t)
            if len(escolhidos) == k:
                break
    return escolhidos


def analisar(df, feats, k=50, mesmo_regime=True):
    """Roda o Radar para o momento atual e devolve tudo que o painel precisa."""
    casos = achar_casos(feats, k=k, mesmo_regime=mesmo_regime)
    c, baixa = df["close"], df["low"]
    tabela, amp, amp_base, alta_casos, alta_base = {}, {}, {}, {}, {}
    for nome, h in HORIZONTES.items():
        futuro = c.shift(-h) / c - 1
        queda = baixa.rolling(h).min().shift(-h) / c - 1
        r, q, base = futuro.loc[casos], queda.loc[casos], futuro.dropna()
        tabela[nome] = {
            "Cenário ruim (p10) %": r.quantile(0.10) * 100,
            "Cenário bom (p90) %": r.quantile(0.90) * 100,
            "Queda média no caminho %": q.mean() * 100,
            "Pior queda no caminho %": q.min() * 100,
        }
        amp[nome] = r.abs().median()                 # movimento típico (em módulo) nos casos parecidos
        amp_base[nome] = base.abs().median()         # movimento típico em todo o histórico
        alta_casos[nome] = (r > 0).mean() * 100
        alta_base[nome] = (base > 0).mean() * 100
    return {"casos": casos, "regime": feats.iloc[-1]["regime"], "tabela": pd.DataFrame(tabela).round(1),
            "amp": amp, "amp_base": amp_base, "alta_casos": alta_casos, "alta_base": alta_base}


def trajetorias(df, casos, horas=168):
    """Variação % do preço nas 'horas' seguintes a cada caso (matriz casos x horas)."""
    c = df["close"]
    m = []
    for t in casos:
        i = df.index.get_loc(t)
        m.append((c.iloc[i:i + horas + 1].values / c.iloc[i] - 1) * 100)
    return np.array([x for x in m if len(x) == horas + 1])


def tabela_casos(df, casos, n=10):
    """Os n casos mais parecidos e o que aconteceu depois de cada um."""
    c, baixa = df["close"], df["low"]
    f24, f7 = c.shift(-24) / c - 1, c.shift(-168) / c - 1
    q7 = baixa.rolling(168).min().shift(-168) / c - 1
    t = pd.DataFrame({"Quando": [f"{x:%d/%m/%Y %Hh}" for x in casos[:n]],
                      "Variação em 24h %": (f24.loc[casos[:n]] * 100).round(1).values,
                      "Variação em 7d %": (f7.loc[casos[:n]] * 100).round(1).values,
                      "Pior queda em 7d %": (q7.loc[casos[:n]] * 100).round(1).values})
    return t


# ---------------------------------------------------------------------------
# AVALIAÇÃO (usa o arquivo de backtest gerado no Colab)
# ---------------------------------------------------------------------------
def nivel_risco(amp, bt, horizonte):
    """Classifica o movimento esperado em baixo/médio/alto, usando os tercis do backtest."""
    g = bt[bt["horizonte"] == horizonte]["amp_radar"]
    q1, q2 = g.quantile([1 / 3, 2 / 3])
    return "baixo" if amp < q1 else ("médio" if amp < q2 else "alto")


def cortes_atr(bt, feats):
    """Faixas (tercis) de volatilidade recente, definidas pelos dias testados no backtest."""
    datas = pd.DatetimeIndex(pd.to_datetime(bt["data"].drop_duplicates(), utc=True))
    atr_testes = feats["atr_rel"].reindex(datas).dropna()
    return atr_testes.quantile([1 / 3, 2 / 3]).tolist()


def nivel_volatilidade(feats, bt):
    """Classifica a volatilidade recente (ATR) em baixa/média/alta."""
    q1, q2 = cortes_atr(bt, feats)
    atual = float(feats["atr_rel"].iloc[-1])
    nivel = "baixa" if atual < q1 else ("média" if atual < q2 else "alta")
    return nivel, atual


def movimento_por_volatilidade(bt, feats):
    """Movimento real médio (%, em módulo) em cada prazo, conforme o nível de volatilidade no dia do teste."""
    q1, q2 = cortes_atr(bt, feats)
    idx = pd.DatetimeIndex(pd.to_datetime(bt["data"], utc=True))
    b = bt.copy()
    b["ATR"] = feats["atr_rel"].reindex(idx).values
    b = b.dropna(subset=["ATR"])
    b["nivel"] = np.where(b["ATR"] < q1, "baixa", np.where(b["ATR"] < q2, "média", "alta"))
    tab = b.pivot_table(index="nivel", columns="horizonte", values="amp_real", aggfunc="mean") * 100
    return tab.reindex(["baixa", "média", "alta"])[list(HORIZONTES)].round(2)


def avaliar_backtest(bt):
    """Três quadros: correlação de risco, risco por grupo e ganho de direção."""
    corr, grupos, direcao = [], {}, []
    for nome in HORIZONTES:
        g = bt[bt["horizonte"] == nome].copy()
        corr.append({"Prazo": nome,
                     "Radar": round(g.amp_radar.corr(g.amp_real, method="spearman"), 3),
                     "Só o regime": round(g.amp_regime.corr(g.amp_real, method="spearman"), 3),
                     "Média geral": round(g.amp_base.corr(g.amp_real, method="spearman"), 3)})
        g["grupo"] = pd.qcut(g.amp_radar, 3, labels=["risco baixo", "risco médio", "risco alto"])
        grupos[nome] = (g.groupby("grupo", observed=True).amp_real.mean() * 100).round(2)
        br = ((g.p_radar - g.resultado) ** 2).mean()
        bb = ((g.p_base - g.resultado) ** 2).mean()
        direcao.append({"Prazo": nome, "Dias testados": len(g),
                        "Ganho da direção sobre o palpite bobo %": round((1 - br / bb) * 100, 2)})
    return (pd.DataFrame(corr).set_index("Prazo"), pd.DataFrame(grupos),
            pd.DataFrame(direcao).set_index("Prazo"))


def parcial(x, y, z):
    """Correlação (por ranking) entre x e y, DESCONTANDO o que z já explica."""
    rx, ry, rz = x.rank().values, y.rank().values, z.rank().values
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def comparar_com_atr(bt, df, feats):
    """Teste mais duro: o Radar ganha de medidas simples de volatilidade recente?
    Os concorrentes usam só o que já se sabia no dia de cada teste."""
    idx = pd.DatetimeIndex(pd.to_datetime(bt["data"], utc=True))
    ret = df["close"].pct_change()
    bench = pd.DataFrame({"ATR": feats["atr_rel"], "vol 24h": ret.rolling(24).std(),
                          "vol 7d": ret.rolling(168).std()}).reindex(idx)
    b = bt.copy()
    for col in bench:
        b[col] = bench[col].values
    b = b.dropna(subset=list(bench.columns))
    corr, parc = [], []
    for nome in HORIZONTES:
        g = b[b["horizonte"] == nome]
        combinado = g.amp_radar.rank() + g["ATR"].rank()   # soma dos rankings: risco do Radar + volatilidade recente
        corr.append({"Prazo": nome,
                     "Radar": round(g.amp_radar.corr(g.amp_real, method="spearman"), 3),
                     "ATR": round(g["ATR"].corr(g.amp_real, method="spearman"), 3),
                     "vol 24h": round(g["vol 24h"].corr(g.amp_real, method="spearman"), 3),
                     "vol 7d": round(g["vol 7d"].corr(g.amp_real, method="spearman"), 3),
                     "Radar+ATR": round(combinado.corr(g.amp_real, method="spearman"), 3)})
        parc.append({"Prazo": nome,
                     "Radar além do ATR": round(parcial(g.amp_radar, g.amp_real, g["ATR"]), 3),
                     "ATR além do Radar": round(parcial(g["ATR"], g.amp_real, g.amp_radar), 3)})
    return pd.DataFrame(corr).set_index("Prazo"), pd.DataFrame(parc).set_index("Prazo")


def avaliar_ao_vivo(live):
    """Para cada prazo: movimento real médio conforme o nível de risco previsto (Radar e ATR)."""
    saida = {}
    for nome in HORIZONTES:
        real = f"amp_real_{nome}"
        g = live.dropna(subset=[real])
        t = pd.DataFrame(index=["baixo", "médio", "alto"])
        for rotulo, col in [("Radar", f"nivel_radar_{nome}"), ("ATR", "nivel_atr")]:
            grupo = g.groupby(col)[real]
            t[f"{rotulo}: leituras"] = grupo.size().reindex(t.index).fillna(0).astype(int)
            t[f"{rotulo}: movimento real médio %"] = (grupo.mean() * 100).reindex(t.index).round(2)
        saida[nome] = t.astype(object).where(t.notna(), "—")   # traço no lugar de vazio
    return saida


# ---------------------------------------------------------------------------
# BUSCADOR DE ATIVOS E VALIDAÇÃO RÁPIDA (para qualquer criptoativo)
# ---------------------------------------------------------------------------
PRIORIDADE = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT", "LTC", "TRX"]
IGNORAR = {"USDC", "FDUSD", "TUSD", "USDP", "BUSD", "DAI", "AEUR", "USD1", "EURI", "USDE", "XUSD", "UST"}
MIN_HORAS = 24 * 365          # histórico mínimo (já com as características prontas) para usar o app


def listar_ativos():
    """Ativos negociados contra USDT na Binance. Devolve {sigla: símbolo}, com os mais conhecidos primeiro."""
    dados = None
    for url in URLS:
        try:
            r = requests.get(f"{url}/api/v3/ticker/price", timeout=30)
            r.raise_for_status()
            dados = r.json()
            break
        except (requests.RequestException, ValueError):
            continue
    if not dados:
        return {a: a + "USDT" for a in PRIORIDADE}
    ativos = {}
    for item in dados:
        s = item.get("symbol", "")
        if s.endswith("USDT") and len(s) > 4:
            base = s[:-4]
            if base not in IGNORAR and base.isalnum():
                ativos[base] = s
    ordem = [a for a in PRIORIDADE if a in ativos] + sorted(a for a in ativos if a not in PRIORIDADE)
    return {a: ativos[a] for a in ordem}


def validacao_rapida(df, feats):
    """Teste rápido para qualquer ativo, só com a volatilidade recente (ATR):
    ela separa os dias calmos dos agitados? Usa uma leitura por dia (mesma hora)."""
    atr = feats["atr_rel"]
    c = df["close"]
    amostra = atr.index[::24]
    q1, q2 = atr.loc[amostra].quantile([1 / 3, 2 / 3])
    nivel = pd.Series(np.where(atr.loc[amostra] < q1, "baixa", np.where(atr.loc[amostra] < q2, "média", "alta")),
                      index=amostra)
    tabela, linhas = {}, []
    for nome, h in HORIZONTES.items():
        real = (c.shift(-h) / c - 1).abs().reindex(amostra)
        ok = real.notna()
        corr = atr.loc[amostra][ok].corr(real[ok], method="spearman")
        tabela[nome] = real[ok].groupby(nivel[ok]).mean() * 100
        if corr >= 0.15:
            leitura = "separa bem"
        elif corr >= 0.05:
            leitura = "separa pouco"
        else:
            leitura = "não separa"
        linhas.append({"Prazo": nome, "Correlação (ATR x movimento real)": round(float(corr), 3),
                       "Dias testados": int(ok.sum()), "Leitura": leitura})
    por_vol = pd.DataFrame(tabela).reindex(["baixa", "média", "alta"])[list(HORIZONTES)].round(2)
    return por_vol, pd.DataFrame(linhas).set_index("Prazo"), (float(q1), float(q2))


# ---------------------------------------------------------------------------
# VARREDURA DO MERCADO (volatilidade atual dos maiores ativos)
# ---------------------------------------------------------------------------
def top_ativos(n=30):
    """Os n maiores ativos contra USDT na Binance, pelo volume negociado nas últimas 24h."""
    dados = None
    for url in URLS:
        try:
            r = requests.get(f"{url}/api/v3/ticker/24hr", timeout=30)
            r.raise_for_status()
            dados = r.json()
            break
        except (requests.RequestException, ValueError):
            continue
    linhas = []
    for item in dados or []:
        s = item.get("symbol", "")
        base = s[:-4]
        if s.endswith("USDT") and len(s) > 4 and base not in IGNORAR and base.isalnum():
            try:
                linhas.append({"Ativo": base, "symbol": s, "Preço (US$)": float(item["lastPrice"]),
                               "Var. 24h (%)": float(item["priceChangePercent"]),
                               "Volume 24h (US$ mi)": float(item["quoteVolume"]) / 1e6})
            except (KeyError, ValueError):
                continue
    if not linhas:   # sem internet: lista básica, sem preços
        linhas = [{"Ativo": a, "symbol": a + "USDT", "Preço (US$)": np.nan, "Var. 24h (%)": np.nan,
                   "Volume 24h (US$ mi)": np.nan} for a in PRIORIDADE]
    return sorted(linhas, key=lambda x: -(x["Volume 24h (US$ mi)"] if x["Volume 24h (US$ mi)"] == x["Volume 24h (US$ mi)"] else 0))[:n]


def baixar_recentes(symbol, dias=365):
    """Só os últimos 'dias' de candles de 1h (rápido: cerca de 9 pedidos para 1 ano)."""
    inicio = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=dias)).isoformat()
    return limpar(baixar_candles(symbol, "1h", inicio=inicio))


def volatilidade_resumo(symbol, dias=365):
    """Volatilidade de agora comparada com o último ano do próprio ativo."""
    return resumo_vol_df(baixar_recentes(symbol, dias))


def resumo_vol_df(df):
    """Mesma conta, a partir de candles já baixados."""
    if len(df) < 24 * 120:        # menos de 120 dias de histórico
        return None
    a = (atr(df) / df["close"]).dropna()
    q1, q2 = a.quantile([1 / 3, 2 / 3])
    atual = float(a.iloc[-1])
    nivel = "baixa" if atual < q1 else ("média" if atual < q2 else "alta")
    return {"Volatilidade (% por hora)": atual * 100, "x o normal": atual / float(a.median()), "nivel": nivel}


def varredura(n=30, dias=365, workers=5):
    """Volatilidade atual dos n maiores ativos. Devolve (tabela, lista de ativos que falharam)."""
    top = top_ativos(n)
    resultados, falhas = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futuros = {ex.submit(volatilidade_resumo, linha["symbol"], dias): linha for linha in top}
        for fut in as_completed(futuros):
            linha = futuros[fut]
            try:
                r = fut.result()
            except Exception:
                r = None
            if r:
                resultados.append({**linha, **r})
            else:
                falhas.append(linha["Ativo"])
    if not resultados:
        return pd.DataFrame(), falhas
    tabela = pd.DataFrame(resultados).sort_values("x o normal", ascending=False).reset_index(drop=True)
    return tabela, falhas


def cotacao_usdt_brl():
    """Cotação do USDT em reais (par USDTBRL da Binance), para mostrar o preço também em R$."""
    for url in URLS:
        try:
            r = requests.get(f"{url}/api/v3/ticker/price", params={"symbol": "USDTBRL"}, timeout=15)
            r.raise_for_status()
            return float(r.json()["price"])
        except (requests.RequestException, ValueError, KeyError):
            continue
    return None


# ---------------------------------------------------------------------------
# EXTRAS DE LAYOUT: persistência do nível e mapa da semana
# ---------------------------------------------------------------------------
def dias_no_nivel(feats, cortes):
    """Há quantos dias seguidos a volatilidade está no mesmo nível (baixa, média ou alta)."""
    diario = feats["atr_rel"].resample("1D").mean().dropna()
    nivel = np.where(diario.values < cortes[0], 0, np.where(diario.values < cortes[1], 1, 2))
    n = 1
    for v in nivel[-2::-1]:
        if v == nivel[-1]:
            n += 1
        else:
            break
    return n


def ritmo_semana(df, dias=365, fuso_h=-3):
    """Movimento médio por hora, por dia da semana e hora do dia (horário de Brasília, UTC-3).
    Devolve uma tabela 7 x 24 em 'vezes a média geral' (1,0 = média)."""
    recorte = df.index[-1] - pd.Timedelta(days=dias)
    d = df[df.index >= recorte]
    mov = d["close"].pct_change().abs() * 100
    idx = mov.index + pd.Timedelta(hours=fuso_h)
    t = pd.DataFrame({"mov": mov.values, "dia": idx.dayofweek, "hora": idx.hour}).dropna()
    mapa = t.pivot_table(index="dia", columns="hora", values="mov", aggfunc="mean")
    mapa = mapa.reindex(index=range(7), columns=range(24))
    return mapa / np.nanmean(mapa.values)


# ---------------------------------------------------------------------------
# COMPARADOR DE ATIVOS E CALENDÁRIO DE NÍVEIS
# ---------------------------------------------------------------------------
def comparar(simbolos, dias=365):
    """Preços de 1h dos ativos escolhidos e um resumo de cada um. Devolve (preços, resumo, falhas)."""
    series, falhas = {}, []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futuros = {ex.submit(baixar_recentes, s, dias): s for s in simbolos}
        for fut in as_completed(futuros):
            s = futuros[fut]
            try:
                series[s] = fut.result()
            except Exception:
                falhas.append(s)
    ordem = [s for s in simbolos if s in series]
    if len(ordem) < 2:
        return None, None, falhas
    precos = pd.concat({s: series[s]["close"] for s in ordem}, axis=1)
    linhas = []
    for s in ordem:
        c = series[s]["close"]
        r = resumo_vol_df(series[s]) or {}
        linhas.append({"Ativo": s[:-4], "Preço (US$)": float(c.iloc[-1]),
                       "Var. 7d (%)": (c.iloc[-1] / c.iloc[-1 - 24 * 7] - 1) * 100 if len(c) > 24 * 7 else np.nan,
                       "Var. 30d (%)": (c.iloc[-1] / c.iloc[-1 - 24 * 30] - 1) * 100 if len(c) > 24 * 30 else np.nan,
                       "nivel": r.get("nivel"), "x o normal": r.get("x o normal", np.nan)})
    return precos, pd.DataFrame(linhas), falhas


def faixa_niveis(feats, cortes, dias=120):
    """Nível de volatilidade (0 = baixa, 1 = média, 2 = alta) de cada um dos últimos 'dias' dias."""
    diario = feats["atr_rel"].resample("1D").mean().dropna().tail(dias)
    nivel = np.where(diario.values < cortes[0], 0, np.where(diario.values < cortes[1], 1, 2))
    return diario.index, nivel


def volatilidade_diaria(feats, dias=120):
    """Volatilidade média de cada um dos últimos 'dias' dias (fração por hora)."""
    return feats["atr_rel"].resample("1D").mean().dropna().tail(dias)


# ---------------------------------------------------------------------------
# AVALIAÇÃO RIGOROSA DO PLACAR AO VIVO
# ---------------------------------------------------------------------------
META_INDEPENDENTES = 30      # leituras independentes por ativo e prazo para a avaliação final


def amostra_independente(live, horas):
    """Mantém uma leitura a cada 'horas' horas (ou mais), para que as conferências não se sobreponham."""
    escolhidos, ultimo = [], None
    for i, row in live.sort_values("data").iterrows():
        if ultimo is None or (row["data"] - ultimo) >= pd.Timedelta(hours=horas):
            escolhidos.append(i)
            ultimo = row["data"]
    return live.loc[escolhidos]


def correlacao_com_ic(x, y, rodadas=2000, semente=0):
    """Correlação por ranking com intervalo de confiança de 95% (bootstrap). Devolve (r, baixo, alto, n) ou None."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 8:
        return None
    rx, ry = pd.Series(x).rank().values, pd.Series(y).rank().values
    if rx.std() == 0 or ry.std() == 0:
        return None
    r = float(np.corrcoef(rx, ry)[0, 1])
    ix = np.random.default_rng(semente).integers(0, n, (rodadas, n))
    a, b = rx[ix], ry[ix]
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rb = (a * b).sum(1) / den
    baixo, alto = np.nanpercentile(rb, [2.5, 97.5])
    return r, float(baixo), float(alto), n


def _texto_ic(res):
    if res is None:
        return "—"
    r, baixo, alto, _ = res
    f = lambda v: f"{v:.2f}".replace(".", ",")
    return f"{f(r)} ({f(baixo)} a {f(alto)})"


def placar_rigoroso(live):
    """Correlação ao vivo entre o risco previsto (ATR e Radar) e o movimento real, só com leituras independentes.
    Critério definido antes dos resultados: o risco 'funciona' se a correlação do ATR for positiva e o intervalo
    de 95% não incluir zero, com pelo menos META_INDEPENDENTES leituras independentes."""
    linhas, independentes = [], {}
    for nome, h in HORIZONTES.items():
        g = live.dropna(subset=[f"amp_real_{nome}"])
        ind = amostra_independente(g, h) if len(g) else g
        n = len(ind)
        independentes[nome] = n
        if n:
            atr_res = correlacao_com_ic(ind["atr_rel"], ind[f"amp_real_{nome}"])
            rad_res = correlacao_com_ic(ind[f"amp_radar_{nome}"], ind[f"amp_real_{nome}"])
        else:
            atr_res = rad_res = None
        if atr_res is None:
            situacao = f"Poucos dados ({n} de {META_INDEPENDENTES})"
        else:
            _, baixo, alto, _ = atr_res
            if n < META_INDEPENDENTES:
                dica = " (indício positivo)" if baixo > 0 else (" (indício negativo)" if alto < 0 else "")
                situacao = f"Em andamento ({n} de {META_INDEPENDENTES}){dica}"
            elif baixo > 0:
                situacao = "✅ Risco confirmado"
            elif alto < 0:
                situacao = "❌ Relação negativa"
            else:
                situacao = "⚠️ Inconclusivo"
        linhas.append({"Prazo": nome, "Leituras independentes": n,
                       "ATR: correlação (IC 95%)": _texto_ic(atr_res),
                       "Radar: correlação (IC 95%)": _texto_ic(rad_res), "Situação": situacao})
    return pd.DataFrame(linhas).set_index("Prazo"), independentes


# ---------------------------------------------------------------------------
# UTILIDADE PRÁTICA: reduzir a posição quando a volatilidade sobe
# ---------------------------------------------------------------------------
def _metricas_carteira(r, expo=None):
    curva = (1 + r).cumprod()
    anos = len(r) / (24 * 365)
    anual = curva.iloc[-1] ** (1 / anos) - 1
    vol = r.std() * np.sqrt(24 * 365)
    return {"Retorno total (%)": (curva.iloc[-1] - 1) * 100, "Retorno anualizado (%)": anual * 100,
            "Volatilidade anual (%)": vol * 100, "Pior queda (%)": (curva / curva.cummax() - 1).min() * 100,
            "Retorno por unidade de risco": anual / vol if vol else np.nan,
            "Posição média (%)": 100.0 if expo is None else float(expo.mean() * 100)}


def gestao_por_volatilidade(df, taxa=0.001, piso=0.25, teto=1.0, dias_minimos=180):
    """Simulação histórica: manter a posição cheia quando a volatilidade está normal e reduzi-la (até 'piso')
    quando sobe. Nunca alavanca (teto 1,0). A posição de cada dia só usa dados dos dias anteriores.
    Custo: 'taxa' (0,1% = 0,001) sobre o que for negociado a cada mudança de posição.
    Devolve (curvas, resumo)."""
    c = df["close"]
    ret = c.pct_change().fillna(0.0)
    atr_dia = (atr(df) / c).resample("1D").mean()
    normal = atr_dia.expanding(min_periods=dias_minimos).median()       # "o normal" conhecido até o dia
    expo_dia = (normal / atr_dia).clip(piso, teto).shift(1)             # decidida ao fim do dia, vale no seguinte
    expo = pd.Series(expo_dia.reindex(c.index.normalize()).values, index=c.index).dropna()
    ret = ret.loc[expo.index]
    giro = expo.diff().abs().fillna(0.0)
    gestao = expo * ret - giro * taxa
    curvas = pd.DataFrame({"Comprar e segurar": (1 + ret).cumprod(), "Gestão por volatilidade": (1 + gestao).cumprod(),
                           "Posição": expo})
    resumo = pd.DataFrame({"Comprar e segurar": _metricas_carteira(ret),
                           "Gestão por volatilidade": _metricas_carteira(gestao, expo)})
    return curvas, resumo


# ---------------------------------------------------------------------------
# VALIDAÇÃO AMPLA (30 maiores ativos)
# ---------------------------------------------------------------------------
def resumo_validacao_ampla(v):
    """Resumo da validação ampla (uma linha por ativo): mediana das correlações e % de ativos em que a volatilidade
    'separa bem' (correlação a partir de 0,15) ou 'não separa' (abaixo de 0,05), por prazo."""
    saida = {"n": int(len(v))}
    for nome in HORIZONTES:
        col = f"corr_{nome}"
        saida[nome] = {"mediana": float(v[col].median()),
                       "separa_bem": float((v[col] >= 0.15).mean() * 100),
                       "nao_separa": float((v[col] < 0.05).mean() * 100)}
    return saida
