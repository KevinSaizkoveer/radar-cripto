"""
Radar de Situações Parecidas - painel de risco para criptoativos.
Rodar localmente:  streamlit run app.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import streamlit as st

import radar_core as rc

st.set_page_config(page_title="Radar de Situações Parecidas", page_icon="📡", layout="wide", initial_sidebar_state="collapsed")

APP_VERSION = "2.0 (dez/2026)"

# Gráficos combinando com o tema do app (escuro quando o tema do Streamlit for escuro)
ESCURO = st.get_option("theme.base") == "dark"
COR_TEXTO = "#E6EAF2" if ESCURO else "#111111"
if ESCURO:
    plt.rcParams.update({"figure.facecolor": "#0E1117", "axes.facecolor": "#0E1117", "savefig.facecolor": "#0E1117",
                         "text.color": COR_TEXTO, "axes.labelcolor": COR_TEXTO, "xtick.color": COR_TEXTO,
                         "ytick.color": COR_TEXTO, "axes.edgecolor": "#4A5060", "grid.color": "#2A2F3A",
                         "legend.facecolor": "#0E1117", "legend.edgecolor": "#4A5060"})
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

st.markdown("<style>.block-container {padding-top: 2.2rem; max-width: 1200px;}</style>", unsafe_allow_html=True)


def num(v, casas=1):
    """Número no padrão brasileiro: vírgula nos decimais e ponto nos milhares."""
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(v, casas=1):
    return num(v, casas) + "%"


def usd(v):
    return "US$ " + (num(v, 2) if v >= 1 else num(v, 4))


# ---------------------------------------------------------------------------
# Dados (com cache de 1 hora, para não baixar a cada clique)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=86400, show_spinner="Buscando a lista de ativos...")
def lista_ativos():
    return rc.listar_ativos()


@st.cache_data(ttl=3600, max_entries=6, show_spinner="Carregando os dados do ativo (na primeira vez pode levar até 1 minuto)...")
def dados_e_features(symbol):
    df, aviso = rc.carregar_ou_atualizar(symbol)
    return df, rc.calcular_features(df), aviso


@st.cache_data(ttl=3600, max_entries=6, show_spinner="Procurando situações parecidas...")
def radar(symbol, k, mesmo_regime):
    df, feats, _ = dados_e_features(symbol)
    return rc.analisar(df, feats, k=k, mesmo_regime=mesmo_regime)


@st.cache_data(show_spinner=False)
def carregar_backtest(symbol):
    arquivo = rc.PASTA / f"{symbol}_backtest.csv"
    return pd.read_csv(arquivo, parse_dates=["data"]) if arquivo.exists() else None


@st.cache_data(ttl=3600, max_entries=6, show_spinner=False)
def rapida(symbol):
    df, feats, _ = dados_e_features(symbol)
    return rc.validacao_rapida(df, feats)


@st.cache_data(ttl=3600, show_spinner=False)
def teste_atr(symbol):
    df, feats, _ = dados_e_features(symbol)
    return rc.comparar_com_atr(carregar_backtest(symbol), df, feats)


@st.cache_data(ttl=300, show_spinner=False)
def cotacao_brl():
    return rc.cotacao_usdt_brl()


def reais(v):
    """Formata em reais, no padrão brasileiro (R$ 1.234,56)."""
    return "R$ " + (num(v, 2) if v >= 1 else num(v, 4))


@st.cache_data(ttl=3600, max_entries=3, show_spinner="Varrendo o mercado (pode levar até 1 minuto)...")
def varredura_cache(n):
    return rc.varredura(n)


@st.cache_data(ttl=3600, max_entries=8, show_spinner="Simulando...")
def simulacao(symbol, piso):
    df_s, _, _ = dados_e_features(symbol)
    return rc.gestao_por_volatilidade(df_s, piso=piso)


@st.cache_data(ttl=3600, show_spinner=False)
def carregar_validacao_ampla():
    arquivo = rc.PASTA / "validacao_ampla.csv"
    return pd.read_csv(arquivo) if arquivo.exists() else None


@st.cache_data(ttl=600, show_spinner=False)
def rigoroso(symbol):
    return rc.placar_rigoroso(carregar_ao_vivo(symbol))


@st.cache_data(ttl=600, show_spinner=False)
def carregar_ao_vivo(symbol):
    arquivo = rc.PASTA / "placar_ao_vivo.csv"
    if not arquivo.exists():
        return None
    live = pd.read_csv(arquivo, parse_dates=["data"])
    if "symbol" not in live.columns:          # arquivo antigo: só BTC
        live["symbol"] = "BTCUSDT"
    live["symbol"] = live["symbol"].fillna("BTCUSDT")
    return live[live["symbol"] == symbol].drop(columns="symbol").reset_index(drop=True)


@st.cache_data(ttl=3600, max_entries=6, show_spinner="Baixando os ativos (até 1 minuto)...")
def comparar_cache(simbolos):
    return rc.comparar(list(simbolos))


def grafico_barras_dias(diario, cortes):
    """Uma barra por dia: altura = volatilidade média do dia, cor = nível (baixa, média, alta)."""
    valores = diario.values * 100
    q1, q2 = [q * 100 for q in cortes]
    cores = np.where(valores < q1, "#2ecc71", np.where(valores < q2, "#f39c12", "#e74c3c"))
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.bar(diario.index, valores, color=cores, width=0.85)
    ax.bar(diario.index[-1:], valores[-1:], color=cores[-1:], width=0.85, edgecolor=COR_TEXTO, linewidth=1.5)
    ax.axhline(q1, color="gray", lw=0.9, ls="--")
    ax.axhline(q2, color="gray", lw=0.9, ls="--")
    ax.set_ylabel("volatilidade (% por hora)")
    ax.annotate("hoje", (diario.index[-1], valores[-1]), textcoords="offset points", xytext=(0, 6),
                ha="center", fontsize=9)
    ax.legend(handles=[Patch(color="#2ecc71", label="baixa"), Patch(color="#f39c12", label="média"),
                       Patch(color="#e74c3c", label="alta")], loc="upper left", ncol=3, fontsize=8, frameon=False)
    ax.margins(x=0.01)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    fig.tight_layout()
    return fig


def relatorio_figura(sigla, df, feats, cortes, por_vol, nivel_vol, atr_atual, fonte, regime, taxa_brl):
    """Página única (A4) com o resumo de risco do ativo, em fundo branco para imprimir."""
    estilo = {"text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
              "axes.edgecolor": "black", "figure.facecolor": "white", "axes.facecolor": "white",
              "savefig.facecolor": "white", "legend.facecolor": "white", "legend.edgecolor": "#CCCCCC"}
    with plt.rc_context(estilo):
        percentil = float((feats["atr_rel"] < atr_atual).mean() * 100)
        dias_nivel = rc.dias_no_nivel(feats, cortes)
        preco = float(df["close"].iloc[-1])
        cor_nivel = {"baixa": "#1e8e3e", "média": "#e08a00", "alta": "#d93025"}[nivel_vol]
        linha = por_vol.loc[nivel_vol]
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.955, "Radar de Situações Parecidas", fontsize=20, fontweight="bold")
        fig.text(0.07, 0.933, f"{sigla}USDT  ·  gerado em {pd.Timestamp.now(tz='UTC'):%d/%m/%Y %H:%M} UTC  ·  "
                              f"dados até {df.index[-1]:%d/%m/%Y %H:%M} UTC", fontsize=9, color="#555555")
        fig.add_artist(plt.Line2D([0.07, 0.93], [0.922, 0.922], color="#CCCCCC", lw=1))

        fig.text(0.07, 0.895, "Volatilidade recente", fontsize=10, color="#555555")
        fig.text(0.07, 0.862, nivel_vol.upper(), fontsize=26, fontweight="bold", color=cor_nivel)
        fig.text(0.36, 0.895, "Preço", fontsize=10, color="#555555")
        fig.text(0.36, 0.865, usd(preco), fontsize=18, fontweight="bold")
        if taxa_brl:
            fig.text(0.36, 0.845, f"≈ {reais(preco * taxa_brl)}", fontsize=9, color="#555555")
        fig.text(0.68, 0.895, "Regime de mercado", fontsize=10, color="#555555")
        fig.text(0.68, 0.865, regime, fontsize=18, fontweight="bold")

        fig.text(0.07, 0.805, f"Está mais agitada que {num(percentil, 0)}% da história do ativo e há {dias_nivel} "
                              f"dia{'s' if dias_nivel != 1 else ''} neste nível ({num(atr_atual * 100, 2)}% por hora).", fontsize=10)
        fig.text(0.07, 0.782, f"Em dias assim, o preço costumou se mexer cerca de {pct(linha['4h'])} em 4h, "
                              f"{pct(linha['24h'])} em 24h e {pct(linha['7d'])} em 7 dias.", fontsize=10)
        fig.text(0.07, 0.762, f"Base: {fonte}.", fontsize=8, color="#555555")

        ax_t = fig.add_axes([0.07, 0.62, 0.86, 0.12])
        ax_t.axis("off")
        niveis = ["baixa", "média", "alta"]
        celulas = [[n.capitalize(), pct(por_vol.loc[n, "4h"]), pct(por_vol.loc[n, "24h"]), pct(por_vol.loc[n, "7d"])] for n in niveis]
        tb = ax_t.table(cellText=celulas, colLabels=["Volatilidade", "Movimento médio em 4h", "em 24h", "em 7 dias"],
                        cellLoc="center", loc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(9)
        tb.scale(1, 1.7)
        for j in range(4):
            tb[(0, j)].set_facecolor("#EEEEEE")
            tb[(niveis.index(nivel_vol) + 1, j)].set_facecolor("#FFF3CD")
        fig.text(0.07, 0.605, "Linha destacada = nível de agora. Valores: movimento real médio (em módulo) do backtest.",
                 fontsize=8, color="#555555")

        recorte = feats.index[-1] - pd.Timedelta(days=90)
        preco_serie = df["close"][df.index >= recorte]
        atr_serie = feats["atr_rel"][feats.index >= recorte] * 100
        ax1 = fig.add_axes([0.1, 0.33, 0.83, 0.23])
        ax1.plot(preco_serie.index, preco_serie.values, color="#1f77b4", lw=1.4)
        ax1.set_ylabel("preço (US$)")
        ax1.set_title("Últimos 90 dias", fontsize=10, loc="left")
        ax1.tick_params(labelbottom=False)
        ax2 = fig.add_axes([0.1, 0.12, 0.83, 0.17], sharex=ax1)
        ax2.plot(atr_serie.index, atr_serie.values, color="black", lw=0.9)
        q1, q2 = [q * 100 for q in cortes]
        topo = max(float(atr_serie.max()), q2 * 1.5)
        ax2.axhspan(0, q1, color="#2ecc71", alpha=0.18)
        ax2.axhspan(q1, q2, color="#f39c12", alpha=0.18)
        ax2.axhspan(q2, topo * 1.05, color="#e74c3c", alpha=0.18)
        ax2.set_ylim(0, topo * 1.05)
        ax2.set_ylabel("volatilidade (% por hora)")
        for ax in (ax1, ax2):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.text(0.07, 0.07, "Aviso: conteúdo informativo, sem recomendação de investimento, consultoria ou oferta. "
                             "Resultado passado não garante resultado futuro.", fontsize=7.5, color="#555555")
        fig.text(0.07, 0.055, "Criptoativos são de alto risco e podem gerar perda total. "
                              "Dados: Binance (candles de 1 hora).", fontsize=7.5, color="#555555")
        fig.patch.set_facecolor("white")
        return fig


def gerar_pdf(*args):
    import io
    from matplotlib.backends.backend_pdf import PdfPages
    fig = relatorio_figura(*args)
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(fig, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def grafico_preco_vol(df, feats, cortes, dias):
    """Preço (em cima) e volatilidade recente com as faixas baixa/média/alta (embaixo)."""
    inicio = feats.index[-1] - pd.Timedelta(days=dias)
    preco = df["close"][df.index >= inicio]
    atr = feats["atr_rel"][feats.index >= inicio] * 100
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(preco.index, preco.values, color="tab:blue", lw=1.5)
    ax1.set_ylabel("preço (US$)")
    ax2.plot(atr.index, atr.values, color=COR_TEXTO, lw=1)
    if cortes is not None:
        q1, q2 = [q * 100 for q in cortes]
        topo = max(float(atr.max()), q2 * 1.5)
        ax2.axhspan(0, q1, color="green", alpha=0.15)
        ax2.axhspan(q1, q2, color="orange", alpha=0.15)
        ax2.axhspan(q2, topo * 1.05, color="red", alpha=0.15)
        ax2.set_ylim(0, topo * 1.05)
    ax2.set_ylabel("volatilidade (% por hora)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
st.title("📡 Radar de Situações Parecidas")
st.caption(f"Painel de contexto e risco para criptoativos · versão {APP_VERSION}. Não é recomendação de investimento.")
ativos = lista_ativos()
lista_siglas = list(ativos)
inicial = st.query_params.get("ativo", "BTC")
sigla = st.selectbox("Ativo (digite para buscar)", lista_siglas,
                     index=lista_siglas.index(inicial) if inicial in lista_siglas else 0)
st.query_params["ativo"] = sigla      # o endereço da página passa a guardar o ativo: dá para salvar nos favoritos
symbol = ativos[sigla]
st.caption("Todos os criptoativos negociados contra USDT na Binance. O backtest completo existe só para BTC e ETH; "
           "para os demais o painel usa uma validação rápida da volatilidade.")

st.sidebar.header("Configuração avançada")
k = st.sidebar.slider("Quantas situações parecidas usar", 20, 200, 50, step=10)
mesmo_regime = st.sidebar.checkbox("Comparar só com o mesmo regime de mercado", value=True)

bt = carregar_backtest(symbol)
validado = (bt is not None and k == 50 and mesmo_regime)
if not validado:
    st.sidebar.warning("Esta configuração não foi validada no backtest. O nível de risco só aparece com "
                       "50 situações, mesmo regime e um ativo que tenha arquivo de backtest.")

# ---------------------------------------------------------------------------
# Carrega tudo
# ---------------------------------------------------------------------------
try:
    df, feats, aviso = dados_e_features(symbol)
except RuntimeError:
    st.error("Não consegui baixar os dados agora e não há dados salvos. Tente de novo em alguns minutos.")
    st.stop()

if len(feats) < rc.MIN_HORAS:
    st.warning(f"{sigla} tem pouco histórico na Binance (o app precisa de cerca de 1,5 ano). "
               "Tente um ativo mais antigo.")
    st.stop()

res = radar(symbol, k, mesmo_regime)

atr_atual = float(feats["atr_rel"].iloc[-1])
if bt is not None:
    nivel_vol, _ = rc.nivel_volatilidade(feats, bt)
    por_vol = rc.movimento_por_volatilidade(bt, feats)
    cortes = rc.cortes_atr(bt, feats)
    fonte = "média do backtest"
else:
    por_vol, tabela_rapida, cortes = rapida(symbol)
    nivel_vol = "baixa" if atr_atual < cortes[0] else ("média" if atr_atual < cortes[1] else "alta")
    fonte = "média da história deste ativo"

if aviso:
    st.warning(aviso)

c1, c2, c3 = st.columns(3)
c1.metric(symbol, usd(float(df["close"].iloc[-1])))
taxa_brl = cotacao_brl()
if taxa_brl:
    c1.caption(f"≈ {reais(float(df['close'].iloc[-1]) * taxa_brl)}")
c2.metric("Regime de mercado", {"bull": "Alta", "bear": "Baixa", "lateral": "Lateral"}[res["regime"]])
c3.metric("Volatilidade recente", nivel_vol.capitalize())
st.caption(f"Dados até {df.index[-1]:%d/%m/%Y %H:%M} UTC, atualizados a cada hora.")
col_b1, col_b2, col_b3, _ = st.columns([1, 1.3, 1.3, 3])
if col_b1.button("🔄 Atualizar agora"):
    st.cache_data.clear()      # esquece os dados guardados e busca tudo de novo
    st.rerun()
if col_b2.button("📄 Gerar relatório em PDF"):
    nome_pdf = f"radar_{sigla}_{pd.Timestamp.now():%Y%m%d}.pdf"
    regime_txt = {"bull": "Alta", "bear": "Baixa", "lateral": "Lateral"}[res["regime"]]
    st.session_state["pdf"] = (nome_pdf, gerar_pdf(sigla, df, feats, cortes, por_vol, nivel_vol, atr_atual, fonte, regime_txt, taxa_brl))
pdf_guardado = st.session_state.get("pdf")
if pdf_guardado and pdf_guardado[0].startswith(f"radar_{sigla}_"):
    col_b3.download_button("⬇️ Baixar o PDF", data=pdf_guardado[1], file_name=pdf_guardado[0], mime="application/pdf")

aba_hoje, aba_ritmo, aba_radar, aba_placar, aba_comparar, aba_mercado, aba_como = st.tabs(
    ["Hoje", "Ritmo", "Radar", "Placar", "Comparar", "Mercado", "Metodologia"])

# ---------------------------------------------------------------------------
# Aba HOJE
# ---------------------------------------------------------------------------
with aba_hoje:
    st.subheader("Risco agora")
    linha = por_vol.loc[nivel_vol]
    banner = {"baixa": st.success, "média": st.warning, "alta": st.error}[nivel_vol]
    banner(f"**Volatilidade {nivel_vol.upper()}** ({num(atr_atual * 100, 2)}% por hora). Em dias assim, o preço costumou "
           f"se mexer cerca de **{pct(linha['4h'])}** em 4h, **{pct(linha['24h'])}** em 24h e "
           f"**{pct(linha['7d'])}** em 7 dias ({fonte}).")
    percentil = float((feats["atr_rel"] < atr_atual).mean() * 100)
    dias_nivel = rc.dias_no_nivel(feats, cortes)
    st.markdown(
        f"""<div style="position:relative;height:16px;border-radius:8px;margin:14px 0 6px 0;
        background:linear-gradient(90deg,#2ecc71 0%,#2ecc71 33%,#f39c12 33%,#f39c12 67%,#e74c3c 67%,#e74c3c 100%);">
        <div style="position:absolute;left:{percentil:.1f}%;top:-15px;transform:translateX(-50%);font-size:18px;line-height:1;">▼</div></div>
        <div style="display:flex;justify-content:space-between;font-size:12px;opacity:.7;"><span>calma</span><span>normal</span><span>agitada</span></div>""",
        unsafe_allow_html=True)
    st.caption(f"Hoje {sigla} está mais agitado que {num(percentil, 0)}% da história dele. "
               f"Há {dias_nivel} dia{'s' if dias_nivel != 1 else ''} seguido{'s' if dias_nivel != 1 else ''} em volatilidade {nivel_vol}.")
    st.markdown("**Volatilidade dia a dia**")
    dias_barras = st.radio("Dias no gráfico de barras", [60, 120, 180], index=1, horizontal=True,
                           format_func=lambda d: f"{d} dias")
    st.pyplot(grafico_barras_dias(rc.volatilidade_diaria(feats, dias_barras), cortes))
    st.caption("Cada barra é um dia: a altura é a volatilidade média do dia e a cor é o nível (verde = baixa, "
               "laranja = média, vermelha = alta). As linhas tracejadas separam os níveis. A barra com borda preta é hoje.")
    with st.expander("Ver todos os níveis"):
        st.dataframe(por_vol)
        st.caption("Movimento real médio (%, em módulo) conforme o nível de volatilidade no dia do teste. "
                   "As faixas baixa, média e alta dividem os dias testados em três grupos iguais.")
    dias = st.radio("Período do gráfico", [30, 90, 180], index=1, horizontal=True, format_func=lambda d: f"{d} dias")
    st.pyplot(grafico_preco_vol(df, feats, cortes, dias))
    st.caption("Embaixo, a linha preta é a volatilidade recente. Faixas: verde = baixa, laranja = média, vermelha = alta.")
    if bt is None:
        st.info(f"{sigla} não tem backtest completo. As faixas e os números acima vêm de uma validação rápida, "
                "só com a volatilidade (veja a aba Placar). O Radar abaixo é só para contexto, sem nível de risco validado.")

    st.subheader("E em reais?")
    valor = st.number_input(f"Quanto você tem (ou pensa em ter) em {sigla}? (R$)", min_value=0.0, value=1000.0, step=100.0)
    p10 = res["tabela"].loc["Cenário ruim (p10) %"]
    linhas_reais = {}
    for nome in rc.HORIZONTES:
        linhas_reais[nome] = {"Movimento típico (± R$)": reais(valor * float(linha[nome]) / 100),
                              "Cenário ruim nos casos parecidos (R$)": "-" + reais(valor * abs(float(p10[nome])) / 100)}
    st.dataframe(pd.DataFrame(linhas_reais).T)
    st.caption("Conta ilustrativa: aplica ao seu valor o movimento médio de dias com a mesma volatilidade e o cenário ruim "
               "(p10) dos casos parecidos. Descreve o passado, não prevê o futuro, não considera taxas e não é recomendação.")

    st.subheader("O que o Radar vê: movimento típico em situações parecidas")
    if bt is not None:
        corr_atr, _ = teste_atr(symbol)
        atr_melhor = int((corr_atr["ATR"] >= corr_atr["Radar"]).sum())
        if atr_melhor == 3:
            texto = ("No teste mais duro (neste ativo), a volatilidade recente previu o tamanho do movimento tão bem "
                     "quanto o Radar ou melhor nos 3 prazos. Por isso o painel destaca a volatilidade e mostra o Radar como complemento.")
        elif atr_melhor == 0:
            texto = ("No teste mais duro (neste ativo), o Radar previu o tamanho do movimento melhor que a volatilidade "
                     "recente nos 3 prazos.")
        else:
            texto = (f"No teste mais duro (neste ativo), a volatilidade recente foi melhor que o Radar em {atr_melhor} "
                     "dos 3 prazos. Veja os detalhes na aba Placar.")
        st.caption(texto)
    colunas = st.columns(3)
    for coluna, nome in zip(colunas, rc.HORIZONTES):
        amp, base = res["amp"][nome], res["amp_base"][nome]
        with coluna:
            st.metric(f"Movimento típico em {nome}", f"±{pct(amp * 100)}",
                      f"{num(amp / base)}x o normal", delta_color="off")
            if bt is not None and validado:
                nivel = rc.nivel_risco(amp, bt, nome)
                cor = {"baixo": "green", "médio": "orange", "alto": "red"}[nivel]
                st.markdown(f"Risco segundo o Radar: :{cor}[**{nivel}**]")
            else:
                st.caption("Nível de risco do Radar indisponível (falta o backtest ou a configuração é diferente da validada).")

    st.subheader("Cenários nos casos parecidos")
    cenarios = res["tabela"].rename(index=lambda s: s.replace(" %", ""))
    st.dataframe(cenarios.apply(lambda col: col.map(lambda v: pct(v))))
    st.caption("Cenário ruim e bom: 10% dos casos terminaram pior (ou melhor) que esse valor. "
               "Queda no caminho: o pior ponto atingido antes do fim do prazo.")

    with st.expander("E a direção? Vai subir ou cair?"):
        st.write("No backtest, a previsão de direção do Radar **não superou o palpite bobo** "
                 "(sempre dizer a média histórica). Por isso ela não é o destaque do painel. "
                 "Os números abaixo são só para consulta.")
        comparacao = pd.DataFrame({"Chance de alta nos casos parecidos %": res["alta_casos"],
                                   "Chance de alta em todo o histórico %": res["alta_base"]}).round(1)
        st.dataframe(comparacao)

# ---------------------------------------------------------------------------
# Aba RITMO
# ---------------------------------------------------------------------------
with aba_ritmo:
    st.subheader("Em que horas o preço mais se mexe")
    mapa = rc.ritmo_semana(df)
    fig_r, ax_r = plt.subplots(figsize=(10, 3.6))
    img = ax_r.imshow(mapa.values, aspect="auto", cmap="YlOrRd", origin="upper")
    ax_r.set_yticks(range(7))
    ax_r.set_yticklabels(["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"])
    ax_r.set_xticks(range(0, 24, 2))
    ax_r.set_xticklabels([f"{h}h" for h in range(0, 24, 2)])
    ax_r.set_xlabel("hora (horário de Brasília)")
    fig_r.colorbar(img, ax=ax_r, label="vezes a média (1,0 = média)")
    fig_r.tight_layout()
    st.pyplot(fig_r)
    nomes_dia = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]
    celulas = mapa.stack().sort_values(ascending=False)
    mais = ", ".join(f"{nomes_dia[d]} {h}h ({num(v)}x)" for (d, h), v in celulas.head(3).items())
    menos = ", ".join(f"{nomes_dia[d]} {h}h ({num(v)}x)" for (d, h), v in celulas.tail(3).items())
    st.markdown(f"**Mais agitado:** {mais}.  \n**Mais calmo:** {menos}.")
    st.caption("Média dos últimos 12 meses do movimento por hora, em horário de Brasília (UTC-3). "
               "Descreve o passado e não garante que o padrão se repita.")

# ---------------------------------------------------------------------------
# Aba RADAR
# ---------------------------------------------------------------------------
with aba_radar:
    st.subheader(f"As {len(res['casos'])} situações mais parecidas com a de agora")
    m = rc.trajetorias(df, res["casos"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(m.T, color="gray", alpha=0.25, lw=1)
    ax.plot(np.median(m, axis=0), color="tab:blue", lw=2.5, label="mediana dos casos")
    ax.axhline(0, color=COR_TEXTO, lw=0.8)
    ax.set_xlabel("horas depois")
    ax.set_ylabel("variação do preço (%)")
    ax.legend()
    st.pyplot(fig)
    st.caption("Cada linha cinza é uma situação do passado. Quanto mais aberto o leque, maior a incerteza.")

    st.subheader("Os 10 casos mais parecidos")
    st.dataframe(rc.tabela_casos(df, res["casos"]), hide_index=True)

# ---------------------------------------------------------------------------
# Aba PLACAR
# ---------------------------------------------------------------------------
with aba_placar:
    st.subheader("O Radar acerta? Resultado do backtest")
    if bt is None:
        st.info(f"{sigla} não tem backtest completo (só BTC e ETH têm). Abaixo, a validação rápida: "
                "a volatilidade recente separa os dias calmos dos agitados neste ativo?")
        st.dataframe(tabela_rapida)
        st.caption("Correlação alta (a partir de 0,15) significa que, quando a volatilidade está alta, o movimento real "
                   "tende a ser maior. Regra prática, não um teste estatístico formal. Uma leitura por dia, "
                   "com as faixas definidas pela história inteira do ativo.")
        st.markdown("Movimento real médio (%) conforme o nível de volatilidade:")
        st.dataframe(por_vol)
    else:
        corr, grupos, direcao = rc.avaliar_backtest(bt)
        st.caption(f"Teste walk-forward: {bt['data'].nunique()} dias, de {bt['data'].min():%d/%m/%Y} "
                   f"até {bt['data'].max():%d/%m/%Y}. Cada previsão usou só dados anteriores ao dia.")

        st.markdown("**1. O Radar mede o risco?** Correlação entre o movimento previsto e o real (maior = melhor).")
        st.dataframe(corr)
        st.caption("Se a coluna 'Radar' for maior que 'Só o regime' e 'Média geral', as características agregam informação.")

        st.markdown("**2. Movimento real médio (%) conforme o risco que o Radar previu.**")
        st.dataframe(grupos)
        st.caption("Se 'risco alto' tem movimento real bem maior que 'risco baixo', o medidor funciona.")

        st.markdown("**3. E a direção?** Ganho sobre o palpite bobo (negativo = pior que o palpite bobo).")
        st.dataframe(direcao)
        st.caption("Por isso o painel não indica 'compra' nem 'venda'.")

        corr_atr, parc_atr = teste_atr(symbol)
        st.markdown("**4. Teste mais duro:** o Radar ganha de medidas simples de volatilidade recente? "
                    "Correlação com o movimento real (maior = melhor).")
        st.dataframe(corr_atr)
        st.markdown("O que cada um acrescenta ao outro (correlação parcial):")
        st.dataframe(parc_atr)
        st.caption("Se 'Radar além do ATR' for perto de zero, o Radar não acrescenta nada à volatilidade recente. "
                   "Se 'ATR além do Radar' for bem maior, a medida simples carrega a maior parte do sinal.")
        st.caption("'Radar+ATR' combina os dois por ranking (teste exploratório): se for maior que as duas colunas "
                   "separadas, juntar os dois ajuda.")

    st.divider()
    st.subheader("Placar ao vivo")
    live = carregar_ao_vivo(symbol) if symbol in ("BTCUSDT", "ETHUSDT") else None
    if symbol not in ("BTCUSDT", "ETHUSDT"):
        st.info("O placar ao vivo está ativo só para BTC e ETH por enquanto.")
    elif live is None or live.empty:
        st.info("Ainda não há leituras registradas. O robô automático salva uma leitura a cada 6 horas "
                "e, quando o prazo vence, confere o que aconteceu de verdade.")
    else:
        conferidas = {nome: int(live[f"amp_real_{nome}"].notna().sum()) for nome in rc.HORIZONTES}
        st.caption(f"{len(live)} leituras registradas, de {live['data'].min():%d/%m/%Y %H:%M} até "
                   f"{live['data'].max():%d/%m/%Y %H:%M} UTC. "
                   f"Já conferidas: {conferidas['4h']} (4h), {conferidas['24h']} (24h), {conferidas['7d']} (7d).")
        atraso_h = (pd.Timestamp.now(tz="UTC") - pd.to_datetime(live["data"].max(), utc=True)).total_seconds() / 3600
        if atraso_h > 13:
            st.warning(f"O registro automático parece parado: a última leitura foi há {atraso_h:.0f} horas "
                       "(o normal é uma a cada 6 horas). Veja a aba Actions do GitHub.")
        tabela_rig, indep = rigoroso(symbol)
        st.markdown("**Avaliação rigorosa (só leituras independentes)**")
        st.progress(min(indep["24h"] / rc.META_INDEPENDENTES, 1.0),
                    text=f"Rumo à avaliação final: {indep['24h']} de {rc.META_INDEPENDENTES} leituras independentes em 24h")
        st.dataframe(tabela_rig)
        st.caption("Leituras independentes: uma a cada 4h, 24h ou 7 dias (conforme o prazo), para que as conferências não "
                   "se sobreponham. A correlação compara o risco previsto no momento da leitura com o movimento que de "
                   "fato aconteceu; entre parênteses, o intervalo de confiança de 95%. Critério definido antes dos "
                   f"resultados: o risco funciona se a correlação do ATR for positiva e o intervalo não incluir zero, com "
                   f"pelo menos {rc.META_INDEPENDENTES} leituras independentes. O prazo de 7 dias é só informativo, porque "
                   "leva semanas para juntar dados.")
        with st.expander("Ver as tabelas por nível (detalhe)"):
            st.markdown("Movimento real médio (%) conforme o nível de risco previsto no momento da leitura. "
                        "Se o risco funciona, 'alto' deve ficar acima de 'baixo'. Todas as leituras entram aqui, "
                        "inclusive as que se sobrepõem, então os números são só ilustrativos.")
            for nome, tabela in rc.avaliar_ao_vivo(live).items():
                st.markdown(f"**Prazo de {nome}**")
                st.dataframe(tabela)
            st.caption("Enquanto não houver leituras em 'baixo', não dá para comparar 'alto' com 'baixo'.")
        with st.expander("Ver as últimas leituras"):
            recentes = live.tail(20).iloc[::-1].copy()
            for col in recentes.columns:
                if col.startswith("amp_") or col == "atr_rel":
                    recentes[col] = (recentes[col] * 100).round(2)      # em % para ficar legível
            recentes = recentes.astype(object).where(recentes.notna(), "—")
            st.dataframe(recentes, hide_index=True)
            st.caption("Colunas amp_* e atr_rel em %. 'amp_radar' é o movimento previsto; 'amp_real' é o que aconteceu "
                       "(— enquanto o prazo não venceu).")

    st.divider()
    st.subheader("Na prática: reduzir a posição quando o risco sobe")
    st.markdown("O painel não prevê o preço, mas mede o risco. Uma forma de usar isso é **diminuir a posição quando a volatilidade "
                "sobe** e mantê-la cheia quando está normal. Abaixo, uma simulação com o histórico deste ativo. "
                "A posição de cada dia usa só dados dos dias anteriores, e nunca há alavancagem.")
    piso_pct = st.slider("Posição mínima quando a volatilidade está muito alta", 0, 75, 25, step=5, format="%d%%")
    curvas_s, resumo_s = simulacao(symbol, piso_pct / 100)
    fig_s, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for nome_c, cor_c in (("Comprar e segurar", "#7f8c8d"), ("Gestão por volatilidade", "#16C6A8")):
        ax_a.plot(curvas_s.index, curvas_s[nome_c].values, label=nome_c, color=cor_c, lw=1.5)
        queda_c = curvas_s[nome_c] / curvas_s[nome_c].cummax() - 1
        ax_b.plot(queda_c.index, queda_c.values * 100, color=cor_c, lw=1.1)
    ax_a.set_yscale("log")
    ax_a.set_ylabel("valor de R$ 1 (escala log)")
    ax_a.legend(frameon=False)
    ax_b.set_ylabel("queda desde o topo (%)")
    fig_s.tight_layout()
    st.pyplot(fig_s)
    tabela_s = pd.DataFrame({col_s: [num(resumo_s.loc[lin_s, col_s], 2 if "unidade" in lin_s else 1) for lin_s in resumo_s.index]
                             for col_s in resumo_s.columns}, index=resumo_s.index)
    st.dataframe(tabela_s)
    bh, gv = resumo_s["Comprar e segurar"], resumo_s["Gestão por volatilidade"]
    st.markdown(f"**Neste ativo, na simulação:** a pior queda foi de {pct(bh['Pior queda (%)'])} para {pct(gv['Pior queda (%)'])}, "
                f"a volatilidade anual de {pct(bh['Volatilidade anual (%)'])} para {pct(gv['Volatilidade anual (%)'])} e o retorno "
                f"anualizado de {pct(bh['Retorno anualizado (%)'])} para {pct(gv['Retorno anualizado (%)'])}. "
                f"A posição média ficou em {pct(gv['Posição média (%)'], 0)}.")
    st.caption("Simulação histórica com custo de 0,1% sobre cada mudança de posição. Não considera impostos, spreads, liquidez "
               "nem a possibilidade de o passado não se repetir, e o resultado varia muito de ativo para ativo. "
               "Reduzir a posição costuma diminuir a queda e o risco, mas pode ganhar menos em altas fortes. "
               "É um exercício de gestão de risco, não uma recomendação.")

# ---------------------------------------------------------------------------
# Aba COMPARAR
# ---------------------------------------------------------------------------
with aba_comparar:
    st.subheader("Comparar ativos")
    padrao = [s for s in dict.fromkeys([sigla, "BTC", "ETH"]) if s in ativos][:3]
    escolha = st.multiselect("Escolha de 2 a 4 ativos (digite para buscar)", lista_siglas, default=padrao, max_selections=4)
    if st.button("Comparar"):
        st.session_state["comparar_ligado"] = True
    if len(escolha) < 2:
        st.info("Escolha pelo menos 2 ativos.")
    elif not st.session_state.get("comparar_ligado"):
        st.info("Clique em 'Comparar'. Na primeira vez leva alguns segundos; depois fica guardado por 1 hora.")
    else:
        precos, resumo, falhas_c = comparar_cache(tuple(ativos[s] for s in escolha))
        if precos is None:
            st.error("Não consegui baixar os ativos agora. Tente de novo em alguns minutos.")
        else:
            janela = st.radio("Período", [30, 90, 180, 365], index=1, horizontal=True, format_func=lambda d: f"{d} dias")
            recorte = precos[precos.index >= precos.index[-1] - pd.Timedelta(days=janela)].dropna()
            if len(recorte) < 24:
                st.warning("Esses ativos não têm histórico em comum neste período.")
            else:
                base100 = recorte / recorte.iloc[0] * 100
                fig_c, ax_c = plt.subplots(figsize=(10, 4))
                for col in base100.columns:
                    ax_c.plot(base100.index, base100[col].values, lw=1.6, label=col[:-4])
                ax_c.axhline(100, color="gray", lw=0.8, ls="--")
                ax_c.set_ylabel("preço (início = 100)")
                ax_c.legend()
                fig_c.tight_layout()
                st.pyplot(fig_c)
                st.caption("Todos começam em 100. Quem termina acima de 100 subiu no período, quem termina abaixo caiu.")

            exibir_c = resumo.copy()
            exibir_c["Volatilidade"] = exibir_c["nivel"].map({"baixa": "🟢 baixa", "média": "🟠 média", "alta": "🔴 alta"})
            exibir_c = exibir_c[["Ativo", "Volatilidade", "x o normal", "Preço (US$)", "Var. 7d (%)", "Var. 30d (%)"]]
            st.dataframe(exibir_c, hide_index=True,
                         column_config={"x o normal": st.column_config.NumberColumn(format="%.2f"),
                                        "Preço (US$)": st.column_config.NumberColumn(format="%.4g"),
                                        "Var. 7d (%)": st.column_config.NumberColumn(format="%.1f"),
                                        "Var. 30d (%)": st.column_config.NumberColumn(format="%.1f")})

            diarios = precos.resample("1D").last().pct_change().tail(90).dropna()
            if len(diarios) >= 20:
                corr = diarios.corr()
                fig_k, ax_k = plt.subplots(figsize=(4.8, 3.6))
                img = ax_k.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
                nomes = [s[:-4] for s in corr.columns]
                ax_k.set_xticks(range(len(nomes)))
                ax_k.set_xticklabels(nomes)
                ax_k.set_yticks(range(len(nomes)))
                ax_k.set_yticklabels(nomes)
                for i in range(len(nomes)):
                    for j in range(len(nomes)):
                        ax_k.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                                 color="white" if abs(corr.values[i, j]) > 0.6 else "black")
                fig_k.colorbar(img, ax=ax_k)
                fig_k.tight_layout()
                st.markdown("**Correlação das variações diárias (últimos 90 dias)**")
                st.pyplot(fig_k)
                st.caption("Perto de 1 = os ativos sobem e caem juntos (pouca diversificação). Perto de 0 = andam de forma "
                           "independente. Negativo = tendem a andar em sentidos opostos. Descreve o passado recente.")
            if falhas_c:
                st.caption(f"Não carregaram: {', '.join(sorted(s[:-4] for s in falhas_c))}.")

# ---------------------------------------------------------------------------
# Aba MERCADO
# ---------------------------------------------------------------------------
with aba_mercado:
    st.subheader("Varredura do mercado")
    st.caption("A volatilidade de agora de cada ativo, comparada com o último ano dele mesmo. "
               "Mostra quem está mais agitado. Não prevê a direção do preço.")
    quantos = st.radio("Quantos ativos", [20, 30, 50], index=1, horizontal=True,
                       format_func=lambda x: f"{x} maiores por volume")
    if st.button("Carregar a varredura"):
        st.session_state["varredura_ligada"] = True
    if not st.session_state.get("varredura_ligada"):
        st.info("Clique em 'Carregar a varredura'. Na primeira vez leva até 1 minuto; depois fica guardada por 1 hora.")
    else:
        tabela, falhas = varredura_cache(quantos)
        if tabela.empty:
            st.error("Não consegui carregar a varredura agora. Tente de novo em alguns minutos.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Ativos analisados", len(tabela))
            m2.metric("Em volatilidade alta", int((tabela["nivel"] == "alta").sum()))
            m3.metric("Em volatilidade baixa", int((tabela["nivel"] == "baixa").sum()))
            parte_alta = float((tabela["nivel"] == "alta").mean() * 100)
            clima = " Mercado mais agitado que o normal." if parte_alta >= 50 else (
                " Mercado mais calmo que o normal." if parte_alta <= 15 else "")
            st.markdown(f"**Pulso do mercado:** {num(parte_alta, 0)}% dos ativos analisados estão em volatilidade alta. "
                        f"Num dia típico seria perto de 33%.{clima}")
            mais = ", ".join(tabela["Ativo"].head(5))
            st.markdown(f"**Mais agitados agora (em relação ao normal de cada um):** {mais}")

            exibir = tabela.copy()
            exibir["Nível"] = exibir["nivel"].map({"baixa": "🟢 baixa", "média": "🟠 média", "alta": "🔴 alta"})
            exibir = exibir[["Ativo", "Nível", "x o normal", "Volatilidade (% por hora)", "Preço (US$)",
                             "Var. 24h (%)", "Volume 24h (US$ mi)"]]
            st.dataframe(exibir, hide_index=True,
                         column_config={"x o normal": st.column_config.NumberColumn(format="%.2f"),
                                        "Volatilidade (% por hora)": st.column_config.NumberColumn(format="%.2f"),
                                        "Preço (US$)": st.column_config.NumberColumn(format="%.4g"),
                                        "Var. 24h (%)": st.column_config.NumberColumn(format="%.2f"),
                                        "Volume 24h (US$ mi)": st.column_config.NumberColumn(format="%.0f")})
            st.caption("Nível: baixa, média ou alta em relação aos últimos 12 meses do próprio ativo (terços do histórico). "
                       "'x o normal' é a volatilidade de agora dividida pela mediana do ano. "
                       "A volatilidade como termômetro de risco foi testada só no BTC e no ETH. "
                       "Para outro ativo, abra-o no buscador e veja a aba Placar.")
            if falhas:
                st.caption(f"Não entraram (histórico curto ou falha na Binance): {', '.join(sorted(falhas))}.")

with aba_mercado:
    st.divider()
    st.subheader("Isso vale para o mercado em geral? Validação nos 30 maiores ativos")
    va = carregar_validacao_ampla()
    if va is None or va.empty:
        st.info("A validação ampla ainda não rodou. No GitHub, aba Actions, escolha 'Validação ampla' e clique em Run workflow. "
                "Leva de 10 a 20 minutos e depois o resultado aparece aqui.")
    else:
        resumo_va = rc.resumo_validacao_ampla(va)
        r24 = resumo_va["24h"]
        v1, v2, v3 = st.columns(3)
        v1.metric("Ativos validados", resumo_va["n"])
        v2.metric("Correlação mediana em 24h", num(r24["mediana"], 2))
        v3.metric("Ativos em que a volatilidade 'separa bem' (24h)", f"{num(r24['separa_bem'], 0)}%")
        st.markdown(f"**Em {num(r24['separa_bem'], 0)}% dos ativos a volatilidade recente separa bem os dias calmos dos agitados no "
                    f"prazo de 24h, e em {num(r24['nao_separa'], 0)}% ela não separa** (correlação abaixo de 0,05). "
                    f"Em 4h, a mediana é {num(resumo_va['4h']['mediana'], 2)}; em 7 dias, {num(resumo_va['7d']['mediana'], 2)}.")
        ordenado = va.sort_values("corr_24h")
        cores_va = ["#2ecc71" if v >= 0.15 else ("#f39c12" if v >= 0.05 else "#e74c3c") for v in ordenado["corr_24h"]]
        fig_v, ax_v = plt.subplots(figsize=(10, max(3.5, 0.28 * len(ordenado))))
        ax_v.barh(ordenado["Ativo"], ordenado["corr_24h"], color=cores_va)
        ax_v.axvline(0.15, color=COR_TEXTO, lw=0.8, ls="--")
        ax_v.set_xlabel("correlação entre a volatilidade e o movimento real em 24h (a linha tracejada marca 0,15)")
        fig_v.tight_layout()
        st.pyplot(fig_v)
        mostrar = va[["Ativo", "Anos de histórico", "corr_4h", "corr_24h", "corr_7d", "razao_24h"]].rename(columns={
            "corr_4h": "Correlação 4h", "corr_24h": "Correlação 24h", "corr_7d": "Correlação 7d",
            "razao_24h": "Movimento em dia agitado ÷ calmo (24h)"})
        st.dataframe(mostrar, hide_index=True,
                     column_config={c_: st.column_config.NumberColumn(format="%.2f") for c_ in mostrar.columns if c_ not in ("Ativo",)})
        st.caption(f"Validação rápida (só a volatilidade, uma leitura por dia, histórico completo de cada ativo), gerada em "
                   f"{va['gerado_em'].iloc[0]} UTC. Verde = separa bem (a partir de 0,15), laranja = separa pouco, vermelho = não separa. "
                   "Cuidados: os ativos são os 30 maiores por volume de hoje, então os que perderam relevância ao longo dos anos "
                   "ficam de fora (viés de sobrevivência); as faixas usam a história inteira de cada ativo; e isto não testa o Radar, "
                   "só a volatilidade.")

# ---------------------------------------------------------------------------
# Aba METODOLOGIA
# ---------------------------------------------------------------------------
with aba_como:
    st.subheader("Metodologia")
    st.markdown("""
**O que é.** Um painel de contexto e risco para criptoativos. Ele mede o quanto o preço costuma se mexer a partir das
condições de agora. Não indica compra nem venda e não prevê a direção do preço.

**Dados.** Candles de 1 hora da Binance (pares contra USDT), atualizados a cada hora. O preço em reais usa o par USDT/BRL.

**Como o risco é medido.**
- *Principal:* a volatilidade recente (ATR, o tamanho médio das variações do preço nas últimas horas), classificada em
  baixa, média e alta em relação à história do próprio ativo.
- *Complemento:* o Radar. Cada hora do histórico vira uma "impressão digital" com 9 números (tendência, momentum, RSI,
  volatilidade, volume e posição nos últimos 90 dias). O Radar procura no passado os momentos mais parecidos com agora,
  no mesmo regime de mercado, e mostra o que aconteceu depois.

**O que a validação mostrou** (teste walk-forward, em que cada previsão usa só dados anteriores ao dia; BTC e ETH, 2020 a 2026):
- **Risco** (tamanho do movimento): é previsível. Dias de volatilidade alta tiveram movimentos bem maiores que os de baixa.
- A **volatilidade recente sozinha** previu o tamanho do movimento tão bem quanto o Radar, ou melhor, na maioria dos prazos
  (correlação no BTC: 0,34, 0,27 e 0,16 contra 0,28, 0,22 e 0,12 do Radar, em 4h, 24h e 7 dias). No ETH, o Radar+ATR foi um
  pouco melhor em 7 dias (0,18 contra 0,14), um indício que o BTC não confirmou.
- **Direção** (sobe ou cai): não superou o palpite bobo (sempre dizer a média histórica). Por isso o painel não indica direção.
- Para os demais ativos, o painel usa uma validação rápida, só com a volatilidade (aba Placar). A aba Mercado mostra essa validação
  nos 30 maiores ativos, para ver se o resultado vale além de BTC e ETH.

**Limitações.**
- O passado não garante o futuro, e criptoativos mudam de regime rápido.
- Notícias e eventos inesperados não entram nos indicadores.
- Boa parte do sinal de risco vem da persistência da volatilidade, um efeito conhecido: períodos agitados tendem a continuar agitados.
- O placar ao vivo (previsões conferidas com dados novos) ainda está em construção, e é ele que dará a evidência fora da amostra.
  Critério definido antes dos resultados: o risco "funciona" se a correlação ao vivo entre o ATR e o movimento real for positiva e o
  intervalo de confiança de 95% não incluir zero, com pelo menos 30 leituras independentes (uma a cada 24h) por ativo.

**Aviso legal.** Este conteúdo é informativo. Não é recomendação de investimento, consultoria financeira nem oferta de
compra ou venda. Criptoativos são de alto risco e podem gerar perda total do valor investido. As decisões são de
responsabilidade de quem usa. Não há garantia de precisão nem de disponibilidade dos dados. O app não pede nem guarda dados pessoais.
""")

    st.subheader("Status do sistema")
    status = [("Versão do app", APP_VERSION), ("Fonte dos dados", "Binance (candles de 1 hora)"),
              (f"Dados de {sigla} até", f"{df.index[-1]:%d/%m/%Y %H:%M} UTC")]
    for s in ("BTCUSDT", "ETHUSDT"):
        lv = carregar_ao_vivo(s)
        status.append((f"Placar ao vivo {s[:-4]}", "sem leituras ainda" if lv is None or lv.empty
                       else f"{len(lv)} leituras, a última em {lv['data'].max():%d/%m/%Y %H:%M} UTC"))
    st.dataframe(pd.DataFrame(status, columns=["Item", "Situação"]), hide_index=True)

    with st.expander("Glossário"):
        st.markdown("""
- **Volatilidade recente (ATR):** o tamanho médio das variações do preço nas últimas horas.
- **Regime de mercado:** alta, baixa ou lateral, conforme o preço esteja acima, abaixo ou perto da média de 200 dias.
- **p10 e p90:** em 10% dos casos parecidos o resultado foi pior (p10) ou melhor (p90) que esse valor.
- **Queda no caminho:** o pior ponto atingido antes do fim do prazo.
- **Backtest walk-forward:** teste que usa só dados anteriores a cada dia, sem olhar o futuro.
- **Palpite bobo:** sempre dizer a média histórica. É o adversário que o Radar precisa vencer.
- **Correlação:** de -1 a 1; perto de 1 os números andam juntos, perto de 0 não têm relação.
""")

    with st.expander("O que mudou em cada versão"):
        st.markdown("""
- **2.0 (dez/2026):** buscador de qualquer criptoativo da Binance, aba Mercado (varredura dos maiores), aba Comparar,
  aba Ritmo (mapa da semana), termômetro e barras diárias de volatilidade, cálculo em reais, relatório em PDF,
  alertas no celular, placar ao vivo de BTC e ETH, números no padrão brasileiro.
- **1.x:** Radar de situações parecidas, backtest walk-forward, teste contra a volatilidade simples e primeiro placar ao vivo.
""")

st.divider()
st.caption("Dados: Binance (candles de 1 hora). Resultado passado não garante resultado futuro. "
           "Isto não é recomendação de investimento.")
