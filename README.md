# Fiscalização de Velocidade por Trecho

Sistema desktop desenvolvido em Python (Tkinter + Matplotlib + fpdf2) para análise de velocidade média, velocidade instantânea e detecção de excessos de velocidade em um percurso rodoviário fixo de **13 km**, aplicando conceitos fundamentais de Cálculo Diferencial e Integral.

---

## Funcionalidades

- **Validação rigorosa de entradas**:
  - Placa brasileira no formato antigo (`AAA-0000`) e Mercosul (`AAA0A00`), com conversão automática para maiúsculas;
  - Horário de entrada e horário de saída no formato `hh:mm:ss` (24 horas, ex.: `14:30:00`), com cálculo automático do tempo de travessia em minutos (incluindo passagem pela meia-noite, ex.: `23:58:00` até `00:06:00` = `8 min`) e exibição em campo somente leitura;
  - Limite máximo de velocidade editável (padrão `80 km/h`);
  - Extensão do percurso de trecho fixo (`13 km`), exibida no cartão de entrada (`Trecho fixo: 13 km`).
- **Modelagem Matemática (Cálculo 1) e Regra de Infração pelo TVM**:
  - **Critério exclusivo de infração ($v_{\text{méd}} > v_{\text{limite}}$)**: Dispondo apenas dos instantes de entrada e saída nos dois pórticos ($s(0) = 0$ e $s(T) = 13\text{ km}$), o **Teorema do Valor Médio (Lagrange)** garante somente a existência de pelo menos um instante $c \in (0, T)$ em que $v(c) = v_{\text{méd}} = \frac{13}{T/60}$:
    - Quando $v_{\text{méd}} > v_{\text{limite}}$: **INFRAÇÃO COMPROVADA (TVM)**, pois existe obrigatoriamente ao menos um ponto $c \in (0, T)$ com $v(c) = v_{\text{méd}} > v_{\text{limite}}$;
    - Quando $v_{\text{méd}} \le v_{\text{limite}}$: **REGULAR / SEM INFRAÇÃO COMPROVADA**, pois infinitas trajetórias contínuas e deriváveis são compatíveis com a mesma integral $\int_0^T \frac{v(t)}{60}\,dt = 13\text{ km}$ (inclusive velocidade constante $v(t) = v_{\text{méd}} \le v_{\text{limite}}$).
  - **Dois modos de perfil de trajetória na interface**:
    - **Perfil Constante (Mínimo garantido pelo TVM)**: trajetória linear $s(t) = \frac{v_{\text{méd}}}{60}t$, com $v(t) = v_{\text{méd}}$ constante e $a(t) = 0$, sem picos artificiais;
    - **Perfil Oscilatório Simulado (Didático)**: spline cúbica $C^2$ estritamente crescente ($s'(t) > 0$) gerada de forma determinística a partir do hash SHA-256 da placa, usada exclusivamente para demonstrar pontos críticos ($v'(t) = 0$), Teste da Derivada Segunda ($a(t) = v'(t)$), raízes via `brentq` (`SciPy`) e integral numérica (`scipy.integrate.quad`). Eventuais trechos acima do limite quando $v_{\text{méd}} \le v_{\text{limite}}$ são sinalizados como **excesso hipotético da simulação didática**, sem comprovar infração.
- **Visualização Gráfica, Interface e Exportação**:
  - Seletor de **Modo de perfil** acima dos gráficos para alternar em tempo real entre **Constante (Mínimo TVM)** e **Oscilatório Simulado (Didático)**;
  - 5 abas de visualização: **Posição s(t)**, **Velocidade v(t)**, **Vel. × Posição**, **Aceleração a(t)** e **Visão Geral** (alternando entre **Grade 2×2** compacta sem legendas e **Lista de gráficos** com legendas abaixo de cada gráfico, exibindo a placa uma única vez no topo);
  - Painel de resultados diferenciando visualmente **INFRAÇÃO COMPROVADA (TVM)** (vermelho) de **REGULAR / SEM INFRAÇÃO COMPROVADA** (verde) e **excesso hipotético em simulação didática** (âmbar), com análise matemática (TVM e derivadas) e tabela de trechos;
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

> **Observação acadêmica:** Como o sistema recebe apenas a placa e os horários de entrada e saída nos dois pórticos, somente $v_{\text{méd}} > v_{\text{limite}}$ comprova infração pelo Teorema do Valor Médio. O perfil oscilatório $s(t)$ é simulado de maneira determinística apenas para fins didáticos (ilustração de derivadas, pontos críticos e integrais), não substituindo equipamentos metrológicos homologados pelo INMETRO.
