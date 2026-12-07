# Etapa 3 — Rastreamento entre duas câmeras

## Funcionalidades
- Dois vídeos independentes (câmeras A e B).
- Detecção de pessoas com YOLO e rastreamento local com ByteTrack.
- Extração de descritores OSNet (`osnet_x0_25`) por trajetória.
- Associação entre trajetórias por similaridade cosseno e janela temporal.
- IDs globais, vídeos anotados, CSV de detecções, trajetórias, associações e relatório JSON.
- Downloads individuais e ZIP completo; os resultados permanecem na sessão do Streamlit.

## Instalação (Windows)
Recomenda-se Python 3.10 ou 3.11:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install git+https://github.com/KaiyangZhou/deep-person-reid.git
```

Se a instalação do PyTorch falhar, instale primeiro a versão compatível com seu sistema pelo seletor oficial do PyTorch. A execução em CPU é suportada, mas pode ser lenta.

## Executar
```powershell
python -m streamlit run app.py
```

## Sincronização temporal
O instante de cada detecção é calculado como `deslocamento_temporal + quadro/FPS`. Se os dois arquivos começam no mesmo instante, deixe A e B em zero. Se B começa 12 segundos depois de A, use A=0 e B=12. Os deslocamentos precisam compartilhar a mesma referência temporal.

## Parâmetros
- **Transição mínima/máxima:** intervalo plausível entre o último registro na câmera de origem e o primeiro registro na câmera de destino. Ajuste com os vídeos reais.
- **Similaridade mínima OSNet:** limiar cosseno para gerar candidatos; não há valor universal.
- **Permitir A→B e B→A:** habilita ambas as direções.
- **Embedding a cada N frames:** controla a frequência de amostragem visual.

## Limitações desta versão inicial
1. Início/fim do tracklet são aproximações de entrada/saída do campo de visão; ainda não há ROIs configuráveis.
2. Associação gulosa um-para-um, não otimização global.
3. A rota física não é modelada geometricamente; usa apenas direção e janela temporal.
4. Não calcula IDF1/MOTA sem anotações de ground truth.
5. Similaridade visual não comprova identidade.
6. Fragmentação do ByteTrack pode dividir uma pessoa em múltiplos tracklets.

Comece com vídeos curtos, revise os CSVs e os vídeos anotados e só então aumente a duração. Não use o resultado como identificação biométrica ou evidência conclusiva de identidade.
