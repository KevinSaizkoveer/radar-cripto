"""
Testes automáticos do Radar. Rodam no GitHub a cada alteração nos arquivos .py (aba Actions > Testes).
Para rodar no computador: python -m unittest test_radar -v
Não usam internet: os dados são simulados, e a rede é substituída por respostas de mentira.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import alertar
import radar_core as rc
import registrar
import resumo_diario
import validacao_ampla


def serie_com_volatilidade_persistente(horas=24 * 365 * 4, persistencia=0.995, seed=1):
    """Preços simulados em que períodos agitados tendem a continuar agitados (como nos criptoativos reais)."""
    rng = np.random.default_rng(seed)
    log_vol = np.zeros(horas)
    for i in range(1, horas):
        log_vol[i] = persistencia * log_vol[i - 1] + 0.12 * rng.normal()
    retornos = 0.004 * np.exp(log_vol) * rng.normal(size=horas)
    close = 10000 * np.exp(np.cumsum(retornos))
    abre = np.roll(close, 1)
    abre[0] = close[0]
    alta = np.maximum(close, abre) * (1 + np.abs(rng.normal(0, 0.002, horas)) * np.exp(log_vol))
    baixa = np.minimum(close, abre) * (1 - np.abs(rng.normal(0, 0.002, horas)) * np.exp(log_vol))
    idx = pd.date_range("2022-01-01", periods=horas, freq="1h", tz="UTC", name="data")
    return pd.DataFrame({"open": abre, "high": alta, "low": baixa, "close": close,
                         "volume": rng.lognormal(5, 0.5, horas)}, index=idx)


class TestCaracteristicas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = rc.dados_demo(24 * 365 * 4)
        cls.feats = rc.calcular_features(cls.df)

    def test_colunas_e_valores(self):
        for col in rc.COLUNAS:
            self.assertIn(col, self.feats.columns)
        self.assertFalse(self.feats[rc.COLUNAS].isna().any().any())
        self.assertTrue(set(self.feats["regime"].unique()) <= {"bull", "bear", "lateral"})

    def test_sem_olhar_o_futuro(self):
        """As características de cada hora não podem mudar quando chegam dados novos."""
        corte = self.df.index[24 * 365 * 3]
        so_passado = rc.calcular_features(self.df[self.df.index <= corte])
        # a última hora precisa existir: se alguma característica usasse o futuro, ela viraria vazio e seria descartada
        self.assertEqual(so_passado.index[-1], corte, "a última hora ficou sem características (indício de olhar o futuro)")
        pd.testing.assert_frame_equal(self.feats.loc[so_passado.index, rc.COLUNAS], so_passado[rc.COLUNAS],
                                      check_exact=False, rtol=1e-9, atol=1e-12)
        self.assertTrue((self.feats.loc[so_passado.index, "regime"] == so_passado["regime"]).all())


class TestRadar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = rc.dados_demo(24 * 365 * 4)
        cls.feats = rc.calcular_features(cls.df)

    def test_casos_respeitam_as_regras(self):
        casos = rc.achar_casos(self.feats, k=50, espaco_h=24)
        self.assertTrue(0 < len(casos) <= 50)
        limite = self.feats.index[-1] - pd.Timedelta(hours=168)
        self.assertTrue(all(t <= limite for t in casos), "caso sem 7 dias de futuro conhecido")
        horas = sorted(t.timestamp() / 3600 for t in casos)
        self.assertTrue(all(b - a > 24 for a, b in zip(horas, horas[1:])), "casos colados uns nos outros")
        regime = self.feats["regime"].iloc[-1]
        self.assertTrue(all(self.feats.loc[t, "regime"] == regime for t in casos))

    def test_analisar(self):
        res = rc.analisar(self.df, self.feats, k=50)
        tabela = res["tabela"]
        for prazo in rc.HORIZONTES:
            self.assertLessEqual(tabela.loc["Cenário ruim (p10) %", prazo], tabela.loc["Cenário bom (p90) %", prazo])
            self.assertLessEqual(tabela.loc["Pior queda no caminho %", prazo], 0)
            self.assertGreaterEqual(res["amp"][prazo], 0)


class TestNiveisDeVolatilidade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = serie_com_volatilidade_persistente()
        cls.feats = rc.calcular_features(cls.df)
        datas = list(cls.feats.index[::24][:600])
        linhas = []
        rng = np.random.default_rng(3)
        for nome in rc.HORIZONTES:
            for d in datas:
                linhas.append({"data": d, "horizonte": nome, "regime": "bull", "p_radar": 0.5, "p_base": 0.5,
                               "resultado": float(rng.integers(0, 2)), "amp_radar": 0.01, "amp_regime": 0.01,
                               "amp_base": 0.01, "amp_real": 0.01})
        cls.bt = pd.DataFrame(linhas)

    def test_cortes_ordenados_e_niveis(self):
        q1, q2 = rc.cortes_atr(self.bt, self.feats)
        self.assertLess(q1, q2)
        calma, agitada = self.feats.copy(), self.feats.copy()
        calma.iloc[-1, calma.columns.get_loc("atr_rel")] = 0.0
        agitada.iloc[-1, agitada.columns.get_loc("atr_rel")] = 1.0
        self.assertEqual(rc.nivel_volatilidade(calma, self.bt)[0], "baixa")
        self.assertEqual(rc.nivel_volatilidade(agitada, self.bt)[0], "alta")

    def test_movimento_por_volatilidade_tem_tres_niveis(self):
        tab = rc.movimento_por_volatilidade(self.bt, self.feats)
        self.assertEqual(list(tab.index), ["baixa", "média", "alta"])
        self.assertEqual(list(tab.columns), list(rc.HORIZONTES))

    def test_validacao_rapida_enxerga_volatilidade_persistente(self):
        por_vol, tabela, _ = rc.validacao_rapida(self.df, self.feats)
        self.assertGreater(tabela.loc["24h", "Correlação (ATR x movimento real)"], 0.10)
        self.assertGreater(por_vol.loc["alta", "24h"], por_vol.loc["baixa", "24h"])

    def test_validacao_rapida_nao_inventa_sinal(self):
        """Em dados com volatilidade constante, não deve aparecer relação forte."""
        df = rc.dados_demo(24 * 365 * 4)
        feats = rc.calcular_features(df)
        _, tabela, _ = rc.validacao_rapida(df, feats)
        self.assertLess(abs(tabela.loc["24h", "Correlação (ATR x movimento real)"]), 0.12)

    def test_dias_no_nivel(self):
        q = rc.cortes_atr(self.bt, self.feats)
        n = rc.dias_no_nivel(self.feats, q)
        self.assertGreaterEqual(n, 1)


class TestGestaoPorVolatilidade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = serie_com_volatilidade_persistente(24 * 365 * 4)

    def test_posicao_dentro_dos_limites_e_sem_alavancagem(self):
        curvas, _ = rc.gestao_por_volatilidade(self.df, piso=0.25)
        self.assertTrue(curvas["Posição"].between(0.25, 1.0).all())

    def test_sem_olhar_o_futuro(self):
        """A posição de cada hora não pode mudar quando chegam dados novos."""
        curvas_cheia, _ = rc.gestao_por_volatilidade(self.df)
        corte = self.df.index[24 * 365 * 3]
        curvas_parcial, _ = rc.gestao_por_volatilidade(self.df[self.df.index <= corte])
        comum = curvas_parcial.index
        pd.testing.assert_series_equal(curvas_cheia.loc[comum, "Posição"], curvas_parcial["Posição"], check_exact=False, rtol=1e-9)

    def test_piso_igual_ao_teto_vira_comprar_e_segurar_menos_custo_inicial(self):
        curvas, resumo = rc.gestao_por_volatilidade(self.df, piso=1.0, taxa=0.0)
        pd.testing.assert_series_equal(curvas["Gestão por volatilidade"], curvas["Comprar e segurar"],
                                       check_names=False, check_exact=False, rtol=1e-9)

    def test_reduz_risco_quando_a_volatilidade_e_persistente(self):
        _, resumo = rc.gestao_por_volatilidade(self.df, piso=0.25)
        self.assertLess(resumo.loc["Volatilidade anual (%)", "Gestão por volatilidade"],
                        resumo.loc["Volatilidade anual (%)", "Comprar e segurar"])
        self.assertGreaterEqual(resumo.loc["Pior queda (%)", "Gestão por volatilidade"],
                                resumo.loc["Pior queda (%)", "Comprar e segurar"] - 1e-9)


class TestValidacaoAmpla(unittest.TestCase):
    def test_validar_ativo_e_resumo(self):
        series = {"AAAUSDT": serie_com_volatilidade_persistente(24 * 365 * 3, seed=1),
                  "BBBUSDT": serie_com_volatilidade_persistente(24 * 365 * 3, seed=2)}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rc, "PASTA", Path(tmp)), \
                mock.patch.object(validacao_ampla, "ARQ", Path(tmp) / "validacao_ampla.csv"), \
                mock.patch.object(rc, "top_ativos", lambda n=30: [{"symbol": s} for s in list(series) + ["CCCUSDT", "DDDUSDT"]]), \
                mock.patch.object(rc, "baixar_candles", lambda symbol, intervalo, inicio=None: self._baixar(series, symbol)):
            validacao_ampla.main(n=4, workers=2)
            tabela = pd.read_csv(Path(tmp) / "validacao_ampla.csv")
        self.assertEqual(sorted(tabela["Ativo"]), ["AAA", "BBB"])            # CCC falhou e DDD tem histórico curto
        self.assertTrue((tabela["corr_24h"] > 0.10).all())                  # volatilidade persistente: deve aparecer
        self.assertIn("CCC", tabela["falharam"].iloc[0])
        resumo = rc.resumo_validacao_ampla(tabela)
        self.assertEqual(resumo["n"], 2)
        self.assertEqual(resumo["24h"]["nao_separa"], 0.0)

    @staticmethod
    def _baixar(series, symbol):
        if symbol == "CCCUSDT":
            raise RuntimeError("falha de rede")
        if symbol == "DDDUSDT":
            return rc.dados_demo(24 * 60)                                    # só 60 dias de histórico
        return series[symbol]

    def test_resumo_separa_bem_e_nao_separa(self):
        v = pd.DataFrame({"corr_4h": [0.3, 0.2, 0.0, 0.1], "corr_24h": [0.3, 0.14, 0.01, 0.2], "corr_7d": [0.1, 0.1, 0.0, 0.2]})
        r = rc.resumo_validacao_ampla(v)
        self.assertEqual(r["24h"]["separa_bem"], 50.0)
        self.assertEqual(r["24h"]["nao_separa"], 25.0)


class TestCorrelacaoParcial(unittest.TestCase):
    def test_parcial(self):
        rng = np.random.default_rng(0)
        z = pd.Series(rng.normal(size=3000))
        x = z + 0.1 * rng.normal(size=3000)           # x é quase só z
        w = pd.Series(rng.normal(size=3000))          # w traz informação própria
        y = z + w
        self.assertLess(abs(rc.parcial(x, y, z)), 0.15)
        self.assertGreater(rc.parcial(w, y, z), 0.5)


class TestPlacarRigoroso(unittest.TestCase):
    @staticmethod
    def _live(n=400, relacao=True, seed=5):
        rng = np.random.default_rng(seed)
        datas = pd.date_range("2026-01-01", periods=n, freq="6h", tz="UTC")
        atr = np.exp(rng.normal(-5, 0.4, n))
        dados = {"data": datas, "atr_rel": atr}
        for nome in rc.HORIZONTES:
            ruido = np.exp(rng.normal(0, 0.5, n))
            dados[f"amp_radar_{nome}"] = atr * 3
            dados[f"amp_real_{nome}"] = (atr * 3 * ruido) if relacao else np.exp(rng.normal(-3, 0.5, n))
        return pd.DataFrame(dados)

    def test_amostra_independente_respeita_o_espaco(self):
        live = self._live(80)
        ind = rc.amostra_independente(live, 24)
        horas = ind["data"].diff().dropna().dt.total_seconds() / 3600
        self.assertTrue((horas >= 24).all())
        self.assertEqual(len(ind), 20)          # 80 leituras a cada 6h = 20 dias

    def test_ic_cobre_zero_no_ruido_e_nao_cobre_com_sinal(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=150)
        r, baixo, alto, n = rc.correlacao_com_ic(x, rng.normal(size=150))
        self.assertLess(baixo, 0)
        self.assertGreater(alto, 0)
        r, baixo, alto, n = rc.correlacao_com_ic(x, x + 0.5 * rng.normal(size=150))
        self.assertGreater(baixo, 0.5)
        self.assertEqual(rc.correlacao_com_ic(x, x + 0.5)[0], rc.correlacao_com_ic(x, x + 0.5)[0])   # determinístico

    def test_poucos_dados_nao_conclui(self):
        tabela, indep = rc.placar_rigoroso(self._live(24))
        self.assertTrue(tabela.loc["24h", "Situação"].startswith(("Poucos dados", "Em andamento")))
        self.assertLess(indep["24h"], rc.META_INDEPENDENTES)

    def test_confirma_quando_ha_relacao_e_dados_suficientes(self):
        tabela, indep = rc.placar_rigoroso(self._live(400, relacao=True))
        self.assertGreaterEqual(indep["24h"], rc.META_INDEPENDENTES)
        self.assertEqual(tabela.loc["24h", "Situação"], "✅ Risco confirmado")

    def test_nao_confirma_sem_relacao(self):
        tabela, _ = rc.placar_rigoroso(self._live(400, relacao=False))
        self.assertNotEqual(tabela.loc["24h", "Situação"], "✅ Risco confirmado")


class TestRegistrador(unittest.TestCase):
    def test_registra_sem_duplicar_e_confere_prazos(self):
        df = rc.dados_demo(24 * 365 * 3)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rc, "PASTA", Path(tmp)), \
                mock.patch.object(registrar, "ARQ", Path(tmp) / "placar_ao_vivo.csv"):
            live = registrar.processar("BTCUSDT", None, df=df.iloc[:-300])
            self.assertEqual(len(live), 1)
            live = registrar.processar("BTCUSDT", live, df=df.iloc[:-300])
            self.assertEqual(len(live), 1, "mesma hora registrada duas vezes")
            live = registrar.processar("BTCUSDT", live, df=df)
            self.assertEqual(len(live), 2)
            primeira = live.sort_values("data").iloc[0]
            self.assertFalse(pd.isna(primeira["amp_real_4h"]), "o prazo de 4h já venceu e não foi conferido")
            self.assertFalse(pd.isna(primeira["amp_real_7d"]), "o prazo de 7d já venceu e não foi conferido")


class TestAlertas(unittest.TestCase):
    def test_maquina_de_estados(self):
        sequencia = ["média", "alta", "baixa", "alta", "alta", "média", "média", "alta", "alta"]
        enviados = []
        atual = {"n": None}
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "alertas_config.json"
            config.write_text(json.dumps({"ativos": ["BTCUSDT"]}), encoding="utf-8")
            with mock.patch.dict(os.environ, {"NTFY_TOPIC": "teste"}), mock.patch.object(rc, "PASTA", Path(tmp)), \
                    mock.patch.object(alertar, "ESTADO", Path(tmp) / "estado.json"), \
                    mock.patch.object(alertar, "CONFIG", config), \
                    mock.patch.object(alertar, "enviar", lambda t, titulo, texto, **k: enviados.append(titulo)), \
                    mock.patch.object(rc, "volatilidade_resumo",
                                      lambda s: {"nivel": atual["n"], "Volatilidade (% por hora)": 1.5, "x o normal": 2.0}):
                atual["n"] = "média"
                alertar.main()  # sem estado ainda: só guarda a primeira leitura
                for nivel in sequencia:
                    atual["n"] = nivel
                    alertar.main()
        # 1ª leitura (None) não avisa; "alta" confirmada duas vezes avisa; oscilação não avisa;
        # a melhora logo depois é segurada pela espera de 6h; a nova "alta" avisa de novo
        self.assertEqual(len(enviados), 2, enviados)
        self.assertTrue(all("alta" in t for t in enviados))


class TestFormatacaoEListas(unittest.TestCase):
    def test_numeros_brasileiros(self):
        self.assertEqual(resumo_diario.num(1234.567, 2), "1.234,57")
        self.assertEqual(resumo_diario.num(0.5), "0,5")
        self.assertEqual(resumo_diario.num(-3.14159, 2), "-3,14")

    def test_top_ativos_filtra_e_ordena(self):
        falso = [
            {"symbol": "BTCUSDT", "lastPrice": "100", "priceChangePercent": "1", "quoteVolume": "9000000000"},
            {"symbol": "USDCUSDT", "lastPrice": "1", "priceChangePercent": "0", "quoteVolume": "9500000000"},
            {"symbol": "SOLUSDT", "lastPrice": "10", "priceChangePercent": "2", "quoteVolume": "3000000000"},
            {"symbol": "ETHBTC", "lastPrice": "0.05", "priceChangePercent": "1", "quoteVolume": "100"},
            {"symbol": "ETHUSDT", "lastPrice": "50", "priceChangePercent": "3", "quoteVolume": "6000000000"},
        ]
        resposta = mock.Mock()
        resposta.json.return_value = falso
        with mock.patch.object(rc.requests, "get", return_value=resposta):
            top = rc.top_ativos(10)
        self.assertEqual([t["Ativo"] for t in top], ["BTC", "ETH", "SOL"])   # sem stablecoin e sem par em BTC

    def test_download_pagina_e_descarta_candle_incompleto(self):
        agora = pd.Timestamp.now(tz="UTC").floor("h")
        horas = [agora - pd.Timedelta(hours=h) for h in range(1099, -1, -1)]     # termina na hora atual (incompleta)
        candles = [[int(t.timestamp() * 1000), "1", "2", "0.5", "1.5", "10"] for t in horas]
        paginas = [candles[:1000], candles[1000:]]

        def falso_get(*a, **k):
            r = mock.Mock()
            r.json.return_value = paginas.pop(0)
            return r

        with mock.patch.object(rc.requests, "get", side_effect=falso_get), mock.patch.object(rc.time, "sleep"):
            df = rc.baixar_candles("BTCUSDT", "1h", inicio="2024-01-01")
        self.assertEqual(len(df), 1099, "o candle da hora atual deveria ter sido descartado")
        self.assertTrue(df.index.is_monotonic_increasing)
        self.assertTrue(df.index.is_unique)


def _arquivos(*nomes):
    return all((rc.PASTA / n).exists() for n in nomes)


class TestNumerosPublicados(unittest.TestCase):
    """Se alguém mexer no cálculo e os números mostrados no app mudarem, estes testes avisam."""

    def _comparar(self, simbolo):
        bt = pd.read_csv(rc.PASTA / f"{simbolo}_backtest.csv", parse_dates=["data"])
        df = pd.read_csv(rc.PASTA / f"{simbolo}_1h.csv", index_col="data", parse_dates=True)
        feats = rc.calcular_features(df)
        corr, _, direcao = rc.avaliar_backtest(bt)
        atr, _ = rc.comparar_com_atr(bt, df, feats)
        return corr, direcao, atr

    @unittest.skipUnless(_arquivos("BTCUSDT_backtest.csv", "BTCUSDT_1h.csv"), "arquivos do BTC não encontrados")
    def test_btc(self):
        corr, direcao, atr = self._comparar("BTCUSDT")
        for prazo, v in {"4h": 0.275, "24h": 0.219, "7d": 0.120}.items():
            self.assertAlmostEqual(corr.loc[prazo, "Radar"], v, delta=0.006)
        for prazo, v in {"4h": 0.343, "24h": 0.271, "7d": 0.158}.items():
            self.assertAlmostEqual(atr.loc[prazo, "ATR"], v, delta=0.006)
        self.assertTrue((atr["ATR"] > atr["Radar"]).all(), "no BTC o ATR deveria ganhar do Radar nos 3 prazos")
        self.assertTrue((direcao["Ganho da direção sobre o palpite bobo %"] < 0).all(), "a direção deveria perder do palpite bobo")

    @unittest.skipUnless(_arquivos("ETHUSDT_backtest.csv", "ETHUSDT_1h.csv"), "arquivos do ETH não encontrados")
    def test_eth(self):
        corr, direcao, atr = self._comparar("ETHUSDT")
        for prazo, v in {"4h": 0.247, "24h": 0.207, "7d": 0.163}.items():
            self.assertAlmostEqual(corr.loc[prazo, "Radar"], v, delta=0.006)
        for prazo, v in {"4h": 0.351, "24h": 0.309, "7d": 0.144}.items():
            self.assertAlmostEqual(atr.loc[prazo, "ATR"], v, delta=0.006)
        self.assertTrue((direcao["Ganho da direção sobre o palpite bobo %"] < 0).all())


if __name__ == "__main__":
    unittest.main()
