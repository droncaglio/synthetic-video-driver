# synthetic-video-driver — Paper 2

Geração controlável de **vídeos curtos de situações raras de motorista** (fumar, comer, bocejar, diversidade de gênero) para aumentar dados de **monitoramento de motorista** (*driver monitoring*). Paper 2 do mestrado (PPGI/UFPR).

> **Estado: fase de desenho.** Ainda **não há código executável** neste repositório. Este README registra o que já foi levantado, o que está em definição e os próximos passos. O código entra aqui a partir do Gate 0 (ver abaixo).

## Status do projeto (atualizado em 2026-11-26)

### Já realizado

- **Pivô de escopo (2026-09-10).** O Paper 2 deixou de ser sobre doenças de soja (nunca executado, arquivado) e passou a tratar de geração de vídeo para motorista. Este repositório foi renomeado de `synthetic-augment-soybean` para `synthetic-video-driver`.
- **Definição da tese.** A contribuição é um **método de geração** (clip comum → clip com comportamento raro). A avaliação é por **utilidade downstream**: mesmo modelo, mesmo orçamento, métrica por classe em teste real separado por sujeito, com custo em GPU-horas. É o mesmo protocolo dos Papers 1 e 3.
- **Levantamento bibliográfico.** 115 artigos (geração de vídeo, aumento de dados para reconhecimento de ação, datasets de motorista, fadiga, viés de gênero) foram baixados e indexados na base vetorial do projeto. O texto completo foi lido em 4 eixos.
- **Análise de estratégia (2026-11-02).** Principais conclusões:
  - Não há trabalho com difusão de **vídeo** que gere comportamentos raros de motorista dentro da cabine e meça o ganho em reconhecimento. O nicho está aberto.
  - Para ação, a melhor aposta é um gerador de vídeo nativo (imagem→vídeo a partir de um frame real). Mas, nos trabalhos medidos, **o protocolo de treino, a escolha do frame inicial e o prompt pesaram mais que a arquitetura do gerador**. Isso exige um baseline **sem geração** (perda balanceada, *re-training* do classificador) em toda comparação.
  - Edição quadro a quadro (frames + `ffmpeg`) não cria movimento novo. Ela serve para mudar a **aparência** (gênero, fundo), não para criar a **ação** (levar o cigarro à boca).
  - Riscos mapeados: objetos pequenos (cigarro, pálpebra) podem sumir na geração; dados de cabine em infravermelho; taxa de quadros baixa prejudica eventos rápidos (piscar); vazamento de identidade entre treino e teste.
- **Pipeline proposta: uma receita por tipo de sinal**, cada uma comparada a baselines:

  | Receita | Alvo | Técnica candidata |
  |---|---|---|
  | A. Aparência | gênero, fundo, roupa | edição guiada pelo 1º frame, mantendo o movimento real |
  | B. Mão-objeto | fumar, comer, beber | frame real → imagem-para-vídeo (prompt, keyframes, trajetória) |
  | C. Evento facial | bocejo, olho fechado | curva paramétrica de olho/boca vs. imagem-para-vídeo |
  | D. Baselines | todas | perda balanceada sem geração, oversampling, imagem gerada, texto-para-vídeo |

- **Produto-alvo definido.** O trabalho deve terminar em uma ferramenta executável: um **painel web** em que o usuário escolhe o dataset, define as classes (presets ou prompt), gera, treina e vê os resultados. A arquitetura prevista é uma fila de jobs retomável, porque a geração leva horas a dias. O painel teria prévia com aprovação humana antes do lote e relatório por classe com custo.

### Em desenvolvimento

- **Fechamento do escopo** (decisões pendentes):
  1. Retirar "sem cinto" (não há teste real com essa classe nos datasets levantados) e "sonolência como estado" (exige janelas de 30–60 s, fora de clip curto), trocando por eventos de duração controlada (bocejo, olho fechado longo).
  2. Modalidade dos dados: RGB ou infravermelho.
  3. Tarefa: classificar o clip (sugerido para o 1º ciclo) ou localizar o evento no tempo.
  4. Datasets públicos: candidatos Drive&Act, 3MDAD, YawDD, SynDD2, DMD. Falta confirmar com os colegas que já trabalham com dados de motorista.
- **Janela de GPU.** A workstation (RTX 4500 Ada, 24 GB) está ocupada com o grid do Paper 1.

### Próximos passos

1. **Gate 0, sem treino:** 3 classes (fumar, comer, bocejo) × receitas × ~20 clips. Verificar se o sinal aparece com contato plausível e medir tempo e VRAM reais na Ada. É aqui que o código começa a entrar no repositório.
2. **Gate 1:** só as receitas aprovadas, em 1 dataset, comparadas aos baselines (inclusive o sem geração).
3. **Gate 2:** repetições, varredura de orçamento por classe, 2º dataset e teste de generalização no dataset privado.
4. Em paralelo ao Gate 1: esqueleto do painel (comandos retomáveis + fila de jobs) e `reproduce.py` no padrão dos Papers 1 e 3.

## Repositórios relacionados

| Repositório | Papel |
|---|---|
| `synthetic-allocation-derma` | Paper 1: alocação de dados sintéticos, dermatologia |
| `synthetic-augment-traffic-signs` | Paper 3: aumento de dados para detecção de placas (WVC 2026, aceito) |
| `synthetic-longtail-detection` | Legado: proposta + pipeline de detecção (base dos Papers 2 e 3) |
