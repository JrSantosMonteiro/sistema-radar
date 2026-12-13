# Fiscalização de Velocidade por Trecho

Sistema desktop desenvolvido em Python (Tkinter + Matplotlib + fpdf2) para análise de velocidade média, velocidade instantânea e detecção de excessos de velocidade em um percurso rodoviário fixo de **13 km**, aplicando conceitos fundamentais de Cálculo Diferencial e Integral.

---

## Funcionalidades

- **Validação rigorosa de entradas**:
  - Placa brasileira no formato antigo (`AAA-0000`) e Mercosul (`AAA0A00`), com conversão automática para maiúsculas;
  - Horário de entrada e horário de saída no formato `hh:mm:ss` (24 horas, ex.: `14:30:00`), com cálculo automático do tempo de travessia em minutos (incluindo passagem pela meia-noite, ex.: `23:58:00` até `00:06:00` = `8 min`) e exibição em campo somente leitura;
  - Limite máximo de velocidade editável (padrão `80 km/h`);
  - Extensão do percurso de trecho fixo (`13 km`), exibida no cartão de entrada (`Trecho fixo: 13 km`).
- **Modelagem Matemática (Cálculo 1)**:
  - Função posição $s(t)$ contínua em $[0, T]$, derivável em $(0, T)$ (spline cúbica $C^2$) e estritamente crescente ($s'(t) > 0$), com $s(0)=0$ e $s(T)=13\text{ km}$, gerada de forma determinística a partir do hash SHA-256 da placa;
  - Velocidade instantânea $v(t) = 60 \cdot s'(t)$ (km/h) e aceleração $a(t) = v'(t)$ com derivação analítica e verificação simbólica via `SymPy`;
  - Velocidade média $v_{\text{méd}} = \frac{13}{T/60}$ e localização numérica dos pontos $c \in (0, T)$ do **Teorema do Valor Médio (Lagrange)**;
  - Busca de pontos críticos ($v'(t) = 0$) com **Teste da Derivada Segunda** para determinar o máximo global;
  - Localização das raízes de $v(t) = \text{limite}$ pelo método numérico `brentq` (`SciPy`) e cálculo da distância em excesso por integração numérica (`scipy.integrate.quad`).
- **Visualização Gráfica, Interface e Exportação**:
  - 5 abas de visualização: **Posição s(t)**, **Velocidade v(t)**, **Vel. × Posição**, **Aceleração a(t)** e **Visão Geral** (alternando entre **Grade 2×2** compacta sem legendas e **Lista de gráficos** com legendas abaixo de cada gráfico, exibindo a placa uma única vez no topo);
  - Painel de resultados com destaque de comparação com o limite, indicadores neutros (vermelho apenas para o que ultrapassa o limite), análise matemática (TVM e derivadas) com quebra de linha e rolagem, tabela de trechos em excesso e aviso visível de perfil simulado para fins didáticos;
  - Padronização em português do Brasil com **vírgula decimal** e unidade **`min`** na interface, nos eixos/legendas/dicas dos gráficos e nos relatórios;
  - Inspeção interativa por hover, barra de ferramentas nos gráficos e botões de exportação habilitados somente após a realização de um cálculo (ocultos/desativados no estado inicial e após **Limpar**);
  - Exportação de relatório completo em **PDF** (com fonte Lato e gráficos legendados) ou **TXT**, além da exportação somente dos gráficos em **PDF** (paisagem).

---

## Estrutura do Projeto

```text
sistema-radar-main/
├── calculo.py               # Modelo matemático e geração do relatório TXT
├── interface.py             # Interface gráfica Tkinter/ttk + Matplotlib + Exportação PDF/TXT
├── main.py                  # Ponto de entrada da aplicação desktop
├── fonts/                   # Fonte Lato (licença livre OFL) para relatórios PDF
├── requirements.txt         # Dependências do projeto
├── README.md                # Instruções de uso e compilação
├── tests/
│   └── test_calculo.py      # Testes automatizados com pytest
└── screenshots/             # Capturas de tela dos cenários validados
```

---

## Requisitos e Instalação (Windows 10/11)

Requer **Python 3.10 ou superior** (com `tkinter`, padrão nas instalações oficiais do Python para Windows).

```powershell
cd sistema-radar-main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Como Executar

```powershell
python main.py
```

---

## Como Executar os Testes Automatizados

```powershell
pytest tests/test_calculo.py -v
```

---

## Como Gerar Executável `.exe` para Windows (PyInstaller)

Na pasta raiz do projeto, execute o comando abaixo (em uma única linha):

```powershell
pyinstaller --noconfirm --onefile --windowed --name "Fiscalização de Velocidade por Trecho" --add-data "fonts;fonts" --collect-all matplotlib --collect-all scipy --collect-all sympy main.py
```

O executável será gerado em `dist\Fiscalização de Velocidade por Trecho.exe`.

> **Observação acadêmica:** Como o sistema recebe apenas a placa e o tempo total de travessia, o perfil instantâneo $s(t)$ é simulado de maneira determinística e plausível para fins didáticos, não substituindo equipamentos metrológicos homologados pelo INMETRO.
