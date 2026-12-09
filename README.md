# Sistema de Fiscalização por Trecho (13 km) — Cálculo 1

Sistema desktop desenvolvido em Python (Tkinter + Matplotlib) para análise de velocidade média, velocidade instantânea e detecção de excessos de velocidade em um percurso rodoviário fixo de **13 km**, aplicando conceitos fundamentais de **Cálculo Diferencial e Integral (Cálculo 1)**.

---

## Funcionalidades

- **Validação rigorosa de entradas**:
  - Placa brasileira no formato antigo (`AAA-0000`) e Mercosul (`AAA0A00`), com conversão automática para maiúsculas;
  - Tempo de travessia em minutos decimais (ex.: `10`, `12.5`, `12,5`) ou no formato `mm:ss` (ex.: `10:30`);
  - Limite máximo de velocidade editável (padrão `80 km/h`);
  - Extensão do percurso fixa e não editável (`13 km`).
- **Modelagem Matemática (Cálculo 1)**:
  - Função posição $s(t)$ contínua em $[0, T]$, derivável em $(0, T)$ (spline cúbica $C^2$) e estritamente crescente ($s'(t) > 0$), com $s(0)=0$ e $s(T)=13\text{ km}$, gerada de forma determinística a partir do hash SHA-256 da placa;
  - Velocidade instantânea $v(t) = 60 \cdot s'(t)$ (km/h) e aceleração $a(t) = v'(t)$ com derivação analítica e verificação simbólica via `SymPy`;
  - Velocidade média $v_{\text{méd}} = \frac{13}{T/60}$ e localização numérica dos pontos $c \in (0, T)$ do **Teorema do Valor Médio (Lagrange)**;
  - Busca de pontos críticos ($v'(t) = 0$) com **Teste da Derivada Segunda** para determinar o máximo global;
  - Localização das raízes de $v(t) = \text{limite}$ pelo método numérico `brentq` (`SciPy`) e cálculo da distância em excesso por integração numérica (`scipy.integrate.quad`).
- **Visualização Gráfica e Exportação**:
  - 4 gráficos dedicados (Posição $s(t)$, Velocidade $v(t)$, Velocidade por Posição $v(s)$ e Aceleração $a(t)$) + aba de Visão Geral 2×2;
  - Exportação de relatório completo em **PDF** (com gráficos) ou **TXT**.

---

## Estrutura do Projeto

```text
radar_calculo/
├── calculo.py               # Modelo matemático e cálculos de Cálculo 1
├── interface.py             # Interface gráfica Tkinter/ttk + Matplotlib + Exportação PDF/TXT
├── main.py                  # Ponto de entrada da aplicação desktop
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
cd radar_calculo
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

Na pasta `radar_calculo`, execute o comando abaixo (em uma única linha):

```powershell
pyinstaller --noconfirm --onefile --windowed --name "RadarCalculo13km" --collect-all matplotlib --collect-all scipy --collect-all sympy main.py
```

O executável será gerado em `dist\RadarCalculo13km.exe`.

> **Observação acadêmica:** Como o sistema recebe apenas a placa e o tempo total de travessia, o perfil instantâneo $s(t)$ é simulado de maneira determinística e plausível para fins didáticos, não substituindo equipamentos metrológicos homologados pelo INMETRO.
