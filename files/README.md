# Radar de Situações Parecidas (app)

Painel de risco para criptoativos. Não é recomendação de investimento.

## Arquivos
- `app.py` - o painel (Streamlit)
- `radar_core.py` - dados, características e o Radar
- `requirements.txt` - bibliotecas
- `dados/` - crie esta pasta e coloque dentro os arquivos do seu Google Drive (pasta `radar_cripto`):
  - `BTCUSDT_1h.csv` (histórico, para o app só baixar o que faltar)
  - `BTCUSDT_backtest.csv` (resultado do backtest, usado na aba Placar e no nível de risco)

## Testar no seu computador (opcional)
    pip install -r requirements.txt
    streamlit run app.py

## Publicar de graça (Streamlit Community Cloud)
1. Crie uma conta em github.com e um repositório novo (ex.: `radar-cripto`).
2. Em "Add file > Upload files", envie `app.py`, `radar_core.py`, `requirements.txt` e a pasta `dados` com os dois CSV.
3. Acesse share.streamlit.io, entre com o GitHub e clique em "Create app".
4. Escolha o repositório, deixe o arquivo principal como `app.py` e clique em "Deploy".

O app atualiza os dados a cada hora. Se a Binance bloquear o servidor, ele usa os dados salvos e avisa na tela.
