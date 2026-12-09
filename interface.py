"""
Interface gráfica desktop (Tkinter/ttk + Matplotlib) do Sistema de Fiscalização
por Trecho de 13 km com Cálculo 1.

Apresenta painel de entrada de dados, painel de resultados analíticos, tabela
de trechos em excesso, abas de gráficos interativos (posição, velocidade no
tempo, velocidade por posição e aceleração) e exportação de relatório em PDF/TXT.
"""

from __future__ import annotations

import os
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from fpdf import FPDF
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from calculo import (
    DISTANCIA_PERCURSO_KM,
    LIMITE_PADRAO_KMH,
    ResultadoAnalise,
    analisar_percurso,
    formatar_minutos_para_mmss,
    gerar_relatorio_texto,
)


# Paleta clara e legível
COR_FUNDO = "#F4F6F9"
COR_CARD = "#FFFFFF"
COR_BORDA = "#D8E0EA"
COR_TEXTO = "#1E293B"
COR_SUBTEXTO = "#475569"
COR_PRIMARIA = "#1D4ED8"
COR_VERDE_BG = "#DCFCE7"
COR_VERDE_FG = "#166534"
COR_VERMELHO_BG = "#FEE2E2"
COR_VERMELHO_FG = "#991B1B"
COR_AZUL_CURVA = "#2563EB"
COR_LARANJA = "#D97706"
COR_ROXO = "#7C3AED"


def _texto_pdf_seguro(texto: str) -> str:
    """Garante compatibilidade com fontes padrão Latin-1 do FPDF quando não há TTF."""
    substituicoes = {
        "—": "-",
        "–": "-",
        "∈": "em",
        "≤": "<=",
        "≥": ">=",
        "×": "x",
        "•": "-",
        "²": "^2",
    }
    for orig, sub in substituicoes.items():
        texto = texto.replace(orig, sub)
    return texto.encode("latin-1", errors="replace").decode("latin-1")


class AplicacaoRadarCalculo:
    """Aplicação desktop Tkinter para análise de excesso de velocidade via Cálculo 1."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Radar de Trecho (13 km) — Análise por Cálculo 1")
        self.root.geometry("1380x880")
        self.root.minsize(1080, 720)
        self.root.configure(bg=COR_FUNDO)

        self.resultado_atual: ResultadoAnalise | None = None

        # Variáveis dos campos de entrada
        self.var_placa = tk.StringVar()
        self.var_tempo = tk.StringVar()
        self.var_limite = tk.StringVar(value=f"{LIMITE_PADRAO_KMH:.0f}")
        self.var_distancia = tk.StringVar(value=f"{DISTANCIA_PERCURSO_KM:.0f} km (trecho fixo)")

        # Variáveis dos resultados exibidos
        self.var_res_placa = tk.StringVar(value="—")
        self.var_res_dist = tk.StringVar(value=f"{DISTANCIA_PERCURSO_KM:.2f} km")
        self.var_res_tempo = tk.StringVar(value="—")
        self.var_res_vmed = tk.StringVar(value="—")
        self.var_res_vmax = tk.StringVar(value="—")
        self.var_res_limite = tk.StringVar(value="—")
        self.var_res_dist_exc = tk.StringVar(value="—")
        self.var_res_tempo_exc = tk.StringVar(value="—")
        self.var_res_tvm = tk.StringVar(value="—")

        self._configurar_estilo()
        self._construir_layout()
        self._desenhar_estado_inicial_graficos()

        # Atalho Enter para calcular
        self.root.bind("<Return>", lambda _event: self.ao_calcular())

    def _configurar_estilo(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=COR_FUNDO, foreground=COR_TEXTO, font=("Segoe UI", 10))
        style.configure("TFrame", background=COR_FUNDO)
        style.configure("Card.TFrame", background=COR_CARD, relief="solid", borderwidth=1)
        style.configure(
            "TLabelframe",
            background=COR_CARD,
            foreground=COR_TEXTO,
            bordercolor=COR_BORDA,
            relief="solid",
            borderwidth=1,
        )
        style.configure(
            "TLabelframe.Label",
            background=COR_CARD,
            foreground=COR_PRIMARIA,
            font=("Segoe UI", 10, "bold"),
        )
        style.configure("Card.TLabel", background=COR_CARD, foreground=COR_TEXTO, font=("Segoe UI", 10))
        style.configure(
            "Muted.TLabel", background=COR_CARD, foreground=COR_SUBTEXTO, font=("Segoe UI", 9)
        )
        style.configure(
            "Bold.TLabel", background=COR_CARD, foreground=COR_TEXTO, font=("Segoe UI", 10, "bold")
        )
        style.configure(
            "Header.TLabel", background=COR_FUNDO, foreground=COR_TEXTO, font=("Segoe UI", 14, "bold")
        )
        style.configure(
            "Subheader.TLabel",
            background=COR_FUNDO,
            foreground=COR_SUBTEXTO,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Primary.TButton",
            background=COR_PRIMARIA,
            foreground="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 7),
        )
        style.map(
            "Primary.TButton",
            background=[("active", "#1E40AF"), ("pressed", "#1E3A8A")],
            foreground=[("active", "#FFFFFF")],
        )
        style.configure("Secondary.TButton", padding=(10, 7), font=("Segoe UI", 9))
        style.configure("TNotebook", background=COR_FUNDO, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(12, 6), font=("Segoe UI", 9, "bold"))
        style.configure("Treeview", rowheight=22, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _construir_layout(self) -> None:
        # Cabeçalho superior
        header = ttk.Frame(self.root, padding=(14, 10, 14, 6))
        header.pack(fill="x")
        ttk.Label(
            header,
            text="Fiscalização Eletrônica por Trecho (13 km) — Verificação via Cálculo 1",
            style="Header.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            header,
            text=(
                "Análise de velocidade média (Teorema do Valor Médio), velocidade instantânea v(t) = s'(t), "
                "pontos críticos e integral de excesso em rodovia de 13 km."
            ),
            style="Subheader.TLabel",
        ).pack(anchor="w")

        # Área principal dividida em coluna esquerda (entrada + resultados) e direita (gráficos)
        paned = ttk.PanedWindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        painel_esquerdo = ttk.Frame(paned, width=440)
        painel_direito = ttk.Frame(paned)
        paned.add(painel_esquerdo, weight=0)
        paned.add(painel_direito, weight=1)

        self._construir_painel_entrada(painel_esquerdo)
        self._construir_painel_resultados(painel_esquerdo)
        self._construir_painel_graficos(painel_direito)

    def _construir_painel_entrada(self, parent: ttk.Frame) -> None:
        lf = ttk.LabelFrame(parent, text="Dados de entrada", padding=(10, 8))
        lf.pack(fill="x", padx=(0, 8), pady=(0, 6))
        lf.columnconfigure(1, weight=1)

        # Placa
        ttk.Label(lf, text="Placa do veículo:", style="Bold.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 1)
        )
        self.entry_placa = ttk.Entry(lf, textvariable=self.var_placa, font=("Segoe UI", 10))
        self.entry_placa.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=(0, 1))
        self.entry_placa.bind("<KeyRelease>", self._ao_digitar_placa)
        ttk.Label(lf, text="Formatos: AAA-0000 ou Mercosul AAA0A00", style="Muted.TLabel").grid(
            row=1, column=1, sticky="w", padx=(8, 0), pady=(0, 4)
        )

        # Tempo de travessia
        ttk.Label(lf, text="Tempo de travessia:", style="Bold.TLabel").grid(
            row=2, column=0, sticky="w", pady=(0, 1)
        )
        self.entry_tempo = ttk.Entry(lf, textvariable=self.var_tempo, font=("Segoe UI", 10))
        self.entry_tempo.grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=(0, 1))
        ttk.Label(lf, text="Ex.: 10, 12.5 ou mm:ss (ex.: 10:30)", style="Muted.TLabel").grid(
            row=3, column=1, sticky="w", padx=(8, 0), pady=(0, 4)
        )

        # Limite de velocidade
        ttk.Label(lf, text="Limite da via (km/h):", style="Bold.TLabel").grid(
            row=4, column=0, sticky="w", pady=(0, 4)
        )
        self.entry_limite = ttk.Entry(lf, textvariable=self.var_limite, font=("Segoe UI", 10))
        self.entry_limite.grid(row=4, column=1, sticky="ew", padx=(8, 0), pady=(0, 4))

        # Distância fixa
        ttk.Label(lf, text="Percurso:", style="Bold.TLabel").grid(
            row=5, column=0, sticky="w", pady=(0, 6)
        )
        entry_dist = ttk.Entry(
            lf, textvariable=self.var_distancia, state="readonly", font=("Segoe UI", 10)
        )
        entry_dist.grid(row=5, column=1, sticky="ew", padx=(8, 0), pady=(0, 6))

        # Botões de ação
        frame_btns = tk.Frame(lf, bg=COR_CARD)
        frame_btns.grid(row=6, column=0, columnspan=2, sticky="ew")
        frame_btns.columnconfigure(0, weight=1)
        frame_btns.columnconfigure(1, weight=1)

        self.btn_calcular = ttk.Button(
            frame_btns, text="Calcular", style="Primary.TButton", command=self.ao_calcular
        )
        self.btn_calcular.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_limpar = ttk.Button(
            frame_btns, text="Limpar", style="Secondary.TButton", command=self.ao_limpar
        )
        self.btn_limpar.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.btn_exportar = ttk.Button(
            frame_btns,
            text="Exportar relatório (PDF ou TXT)",
            style="Secondary.TButton",
            command=self.ao_exportar,
        )
        self.btn_exportar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))

    def _construir_painel_resultados(self, parent: ttk.Frame) -> None:
        lf = ttk.LabelFrame(parent, text="Dados do percurso", padding=(10, 8))
        lf.pack(fill="both", expand=True, padx=(0, 8))
        lf.columnconfigure(1, weight=1)

        # Banner de situação (INFRAÇÃO / REGULAR)
        self.lbl_situacao = tk.Label(
            lf,
            text="AGUARDANDO CÁLCULO",
            bg="#E2E8F0",
            fg=COR_TEXTO,
            font=("Segoe UI", 10, "bold"),
            pady=5,
            relief="flat",
        )
        self.lbl_situacao.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))

        campos = [
            ("Placa:", self.var_res_placa),
            ("Distância:", self.var_res_dist),
            ("Tempo:", self.var_res_tempo),
            ("Vel. média:", self.var_res_vmed),
            ("Vel. máxima:", self.var_res_vmax),
            ("Limite:", self.var_res_limite),
            ("Dist. em excesso:", self.var_res_dist_exc),
            ("Tempo em excesso:", self.var_res_tempo_exc),
            ("Ponto(s) TVM:", self.var_res_tvm),
        ]

        for idx, (rotulo, var) in enumerate(campos, start=1):
            ttk.Label(lf, text=rotulo, style="Bold.TLabel").grid(
                row=idx, column=0, sticky="nw", pady=1
            )
            ttk.Label(lf, textvariable=var, style="Card.TLabel", wraplength=290).grid(
                row=idx, column=1, sticky="w", padx=(8, 0), pady=1
            )

        row_base = len(campos) + 1

        # Caixa de explicação matemática do TVM / derivadas
        ttk.Label(lf, text="Análise matemática (TVM e Derivadas):", style="Bold.TLabel").grid(
            row=row_base, column=0, columnspan=2, sticky="w", pady=(5, 2)
        )
        frame_txt = tk.Frame(lf, bg=COR_CARD)
        frame_txt.grid(row=row_base + 1, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        frame_txt.columnconfigure(0, weight=1)
        self.txt_explicacao = tk.Text(
            frame_txt,
            height=3,
            wrap="word",
            font=("Segoe UI", 9),
            bg="#F8FAFC",
            fg=COR_TEXTO,
            relief="solid",
            bd=1,
            padx=5,
            pady=3,
        )
        scroll_txt = ttk.Scrollbar(frame_txt, orient="vertical", command=self.txt_explicacao.yview)
        self.txt_explicacao.configure(yscrollcommand=scroll_txt.set)
        self.txt_explicacao.grid(row=0, column=0, sticky="ew")
        scroll_txt.grid(row=0, column=1, sticky="ns")
        self.txt_explicacao.insert("1.0", "Preencha os dados ao lado e clique em Calcular.")
        self.txt_explicacao.configure(state="disabled")

        # Tabela de pontos de excesso
        ttk.Label(lf, text="Pontos de excesso de velocidade:", style="Bold.TLabel").grid(
            row=row_base + 2, column=0, columnspan=2, sticky="w", pady=(0, 3)
        )

        frame_tree = tk.Frame(lf, bg=COR_CARD)
        frame_tree.grid(row=row_base + 3, column=0, columnspan=2, sticky="nsew")
        lf.rowconfigure(row_base + 3, weight=1)
        frame_tree.rowconfigure(0, weight=1)
        frame_tree.columnconfigure(0, weight=1)

        colunas = ("trecho", "inicio", "fim", "duracao", "distancia", "vmax")
        self.tree_excessos = ttk.Treeview(
            frame_tree, columns=colunas, show="headings", height=4
        )
        cabecalhos = {
            "trecho": "#",
            "inicio": "Início (km | min)",
            "fim": "Fim (km | min)",
            "duracao": "Duração",
            "distancia": "Dist. exc.",
            "vmax": "V. máx",
        }
        larguras = {
            "trecho": 32,
            "inicio": 115,
            "fim": 115,
            "duracao": 68,
            "distancia": 68,
            "vmax": 72,
        }
        for col in colunas:
            self.tree_excessos.heading(col, text=cabecalhos[col])
            self.tree_excessos.column(col, width=larguras[col], anchor="center")

        scroll_y = ttk.Scrollbar(frame_tree, orient="vertical", command=self.tree_excessos.yview)
        self.tree_excessos.configure(yscrollcommand=scroll_y.set)
        self.tree_excessos.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")

    def _construir_painel_graficos(self, parent: ttk.Frame) -> None:
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill="both", expand=True)

        self.figuras: dict[str, Figure] = {}
        self.canvases: dict[str, FigureCanvasTkAgg] = {}

        abas = [
            ("posicao", "1. Posição s(t)"),
            ("velocidade", "2. Velocidade v(t)"),
            ("vel_pos", "3. Velocidade x Posição"),
            ("aceleracao", "4. Aceleração a(t)"),
            ("geral", "5. Visão Geral (4 Gráficos)"),
        ]

        for chave, titulo in abas:
            frame_aba = ttk.Frame(self.notebook, padding=4)
            self.notebook.add(frame_aba, text=titulo)

            fig = Figure(figsize=(7.8, 5.6), dpi=100, facecolor="#FFFFFF")
            canvas = FigureCanvasTkAgg(fig, master=frame_aba)
            toolbar = NavigationToolbar2Tk(canvas, frame_aba, pack_toolbar=False)
            toolbar.update()
            toolbar.pack(side="top", fill="x")
            canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

            self.figuras[chave] = fig
            self.canvases[chave] = canvas

    def _ao_digitar_placa(self, _event: tk.Event) -> None:
        atual = self.var_placa.get()
        maiuscula = atual.upper()
        if atual != maiuscula:
            pos = self.entry_placa.index(tk.INSERT)
            self.var_placa.set(maiuscula)
            self.entry_placa.icursor(pos)

    def _desenhar_estado_inicial_graficos(self) -> None:
        mensagens = {
            "posicao": "Posição s(t) em km\nInforme placa e tempo para gerar o gráfico.",
            "velocidade": "Velocidade instantânea v(t) em km/h\nInforme placa e tempo para gerar o gráfico.",
            "vel_pos": "Velocidade em função da posição (0 a 13 km)\nInforme placa e tempo para gerar o gráfico.",
            "aceleracao": "Aceleração a(t) = v'(t)\nInforme placa e tempo para gerar o gráfico.",
            "geral": "Visão geral dos 4 gráficos de Cálculo 1\nInforme placa e tempo e clique em Calcular.",
        }
        for chave, fig in self.figuras.items():
            fig.clear()
            ax = fig.add_subplot(111)
            ax.set_facecolor("#F8FAFC")
            ax.text(
                0.5,
                0.5,
                mensagens[chave],
                ha="center",
                va="center",
                fontsize=11,
                color=COR_SUBTEXTO,
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            self.canvases[chave].draw()

    def carregar_cenario(self, placa: str, tempo: str, limite: str = "80") -> ResultadoAnalise:
        """Preenche os campos e executa o cálculo programaticamente (útil para testes/capturas)."""
        self.var_placa.set(placa.upper())
        self.var_tempo.set(tempo)
        self.var_limite.set(limite)
        resultado = analisar_percurso(placa, tempo, limite)
        self.resultado_atual = resultado
        self._atualizar_painel_resultados(resultado)
        self._atualizar_graficos(resultado)
        self.root.update_idletasks()
        return resultado

    def ao_calcular(self) -> None:
        try:
            resultado = analisar_percurso(
                self.var_placa.get(),
                self.var_tempo.get(),
                self.var_limite.get(),
            )
        except ValueError as err:
            messagebox.showerror("Entrada inválida", str(err), parent=self.root)
            return
        except Exception as err:
            messagebox.showerror(
                "Erro inesperado",
                f"Não foi possível concluir o cálculo: {err}",
                parent=self.root,
            )
            return

        # Atualiza o campo de placa já normalizado
        self.var_placa.set(resultado.placa)
        self.resultado_atual = resultado
        self._atualizar_painel_resultados(resultado)
        self._atualizar_graficos(resultado)

    def ao_limpar(self) -> None:
        self.resultado_atual = None
        self.var_placa.set("")
        self.var_tempo.set("")
        self.var_limite.set(f"{LIMITE_PADRAO_KMH:.0f}")

        self.var_res_placa.set("—")
        self.var_res_tempo.set("—")
        self.var_res_vmed.set("—")
        self.var_res_vmax.set("—")
        self.var_res_limite.set("—")
        self.var_res_dist_exc.set("—")
        self.var_res_tempo_exc.set("—")
        self.var_res_tvm.set("—")

        self.lbl_situacao.configure(
            text="AGUARDANDO CÁLCULO", bg="#E2E8F0", fg=COR_TEXTO
        )

        self.txt_explicacao.configure(state="normal")
        self.txt_explicacao.delete("1.0", tk.END)
        self.txt_explicacao.insert("1.0", "Preencha os dados ao lado e clique em Calcular.")
        self.txt_explicacao.configure(state="disabled")

        for item in self.tree_excessos.get_children():
            self.tree_excessos.delete(item)

        self._desenhar_estado_inicial_graficos()
        self.entry_placa.focus_set()

    def _atualizar_painel_resultados(self, res: ResultadoAnalise) -> None:
        self.var_res_placa.set(f"{res.placa} ({res.formato_placa})")
        self.var_res_dist.set(f"{res.distancia_total_km:.2f} km")
        self.var_res_tempo.set(
            f"{res.tempo_total_min:.2f} min ({formatar_minutos_para_mmss(res.tempo_total_min)})"
        )
        self.var_res_vmed.set(f"{res.velocidade_media_kmh:.2f} km/h")
        self.var_res_vmax.set(
            f"{res.velocidade_max_kmh:.2f} km/h (em t={res.tempo_vmax_min:.2f} min | km {res.pos_vmax_km:.2f})"
        )
        self.var_res_limite.set(f"{res.limite_kmh:.1f} km/h")

        if res.infracao:
            self.lbl_situacao.configure(
                text="INFRAÇÃO — EXCESSO DE VELOCIDADE",
                bg=COR_VERMELHO_BG,
                fg=COR_VERMELHO_FG,
            )
            self.var_res_dist_exc.set(
                f"{res.distancia_excesso_km:.3f} km ({res.percentual_excesso:.1f}% do percurso)"
            )
            self.var_res_tempo_exc.set(
                f"{res.tempo_excesso_min:.2f} min ({formatar_minutos_para_mmss(res.tempo_excesso_min)})"
            )
        else:
            self.lbl_situacao.configure(
                text="REGULAR — DENTRO DO LIMITE",
                bg=COR_VERDE_BG,
                fg=COR_VERDE_FG,
            )
            self.var_res_dist_exc.set("0,000 km (0,0%)")
            self.var_res_tempo_exc.set("0,00 min (00:00)")

        pontos_str = "; ".join(
            f"c={p.tempo_min:.2f} min (km {p.posicao_km:.2f})" for p in res.pontos_tvm
        )
        self.var_res_tvm.set(pontos_str or "—")

        self.txt_explicacao.configure(state="normal")
        self.txt_explicacao.delete("1.0", tk.END)
        self.txt_explicacao.insert("1.0", res.explicacao_calculo)
        self.txt_explicacao.configure(state="disabled")

        for item in self.tree_excessos.get_children():
            self.tree_excessos.delete(item)

        if res.trechos_excesso:
            for idx, tr in enumerate(res.trechos_excesso, start=1):
                self.tree_excessos.insert(
                    "",
                    "end",
                    values=(
                        idx,
                        f"{tr.pos_inicio_km:.2f} km | {tr.tempo_inicio_min:.2f}m",
                        f"{tr.pos_fim_km:.2f} km | {tr.tempo_fim_min:.2f}m",
                        f"{tr.duracao_min:.2f} min",
                        f"{tr.distancia_km:.3f} km",
                        f"{tr.velocidade_max_kmh:.1f} km/h",
                    ),
                )
        else:
            self.tree_excessos.insert(
                "",
                "end",
                values=("—", "Sem excesso", "Sem excesso", "0,00 min", "0,000 km", "—"),
            )

    def _plotar_posicao(
        self, ax, res: ResultadoAnalise, t: np.ndarray, s: np.ndarray, compacto: bool = False
    ) -> None:
        ax.plot(t, s, color=COR_AZUL_CURVA, linewidth=2.3, label="Posição s(t)")
        # Reta secante ligando (0, 0) a (T, 13)
        ax.plot(
            [0.0, res.tempo_total_min],
            [0.0, res.distancia_total_km],
            linestyle="--",
            color=COR_LARANJA,
            linewidth=1.8,
            label=f"Reta secante (inclinação = {res.velocidade_media_kmh:.1f} km/h)",
        )

        # Pontos do TVM e retas tangentes paralelas à secante
        inclinacao_km_min = res.velocidade_media_kmh / 60.0
        span = 0.14 * res.tempo_total_min
        for idx, pt in enumerate(res.pontos_tvm):
            t_tang = np.array(
                [max(0.0, pt.tempo_min - span), min(res.tempo_total_min, pt.tempo_min + span)]
            )
            s_tang = pt.posicao_km + inclinacao_km_min * (t_tang - pt.tempo_min)
            lbl_tang = "Tangente no ponto c (TVM)" if idx == 0 else None
            lbl_pt = "Ponto(s) c do TVM: s'(c) = v_méd" if idx == 0 else None
            ax.plot(t_tang, s_tang, color="#16A34A", linewidth=2.0, linestyle="-", label=lbl_tang)
            ax.scatter(
                [pt.tempo_min],
                [pt.posicao_km],
                color="#16A34A",
                edgecolor="#FFFFFF",
                s=75 if not compacto else 50,
                zorder=6,
                label=lbl_pt,
            )
            if not compacto:
                ax.annotate(
                    f"c={pt.tempo_min:.2f}m\n({pt.posicao_km:.2f} km)",
                    xy=(pt.tempo_min, pt.posicao_km),
                    xytext=(8, -18),
                    textcoords="offset points",
                    fontsize=8,
                    color="#14532D",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#DCFCE7", ec="#16A34A", alpha=0.9),
                )

        titulo = (
            f"Posição s(t) e TVM — {res.placa}"
            if compacto
            else f"Posição s(t) e Teorema do Valor Médio — {res.placa}"
        )
        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.set_xlabel("Tempo t (min)")
        ax.set_ylabel("Posição s(t) (km)")
        ax.set_xlim(0.0, res.tempo_total_min)
        ax.set_ylim(0.0, res.distancia_total_km * 1.05)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

    def _plotar_velocidade_tempo(
        self, ax, res: ResultadoAnalise, t: np.ndarray, v: np.ndarray, compacto: bool = False
    ) -> None:
        ax.plot(t, v, color=COR_AZUL_CURVA, linewidth=2.2, label="Velocidade v(t) = s'(t)")
        ax.axhline(
            res.limite_kmh,
            color="#DC2626",
            linestyle="--",
            linewidth=1.8,
            label=f"Limite da via ({res.limite_kmh:.0f} km/h)",
        )
        ax.axhline(
            res.velocidade_media_kmh,
            color=COR_LARANJA,
            linestyle=":",
            linewidth=1.8,
            label=f"Velocidade média ({res.velocidade_media_kmh:.1f} km/h)",
        )

        # Regiões acima do limite em vermelho
        acima = v > res.limite_kmh
        if np.any(acima):
            ax.fill_between(
                t,
                res.limite_kmh,
                v,
                where=acima,
                interpolate=True,
                color="#EF4444",
                alpha=0.28,
                label="Trecho em excesso (v > limite)",
            )

        # Marcadores nos cruzamentos v(t) = limite
        if res.cruzamentos_limite_min:
            t_cruz = np.array(res.cruzamentos_limite_min)
            v_cruz = np.full_like(t_cruz, res.limite_kmh)
            ax.scatter(
                t_cruz,
                v_cruz,
                color="#B91C1C",
                marker="X",
                s=65,
                zorder=6,
                label="Cruzamentos v(t) = limite",
            )

        # Marcador no máximo global
        ax.scatter(
            [res.tempo_vmax_min],
            [res.velocidade_max_kmh],
            color=COR_ROXO,
            s=75 if not compacto else 50,
            zorder=7,
            label=f"Máximo: {res.velocidade_max_kmh:.1f} km/h",
        )
        if not compacto:
            offset_y = -24 if res.velocidade_max_kmh < res.limite_kmh * 0.96 else 8
            ax.annotate(
                f"Máx: {res.velocidade_max_kmh:.1f} km/h\n(t={res.tempo_vmax_min:.2f}m)",
                xy=(res.tempo_vmax_min, res.velocidade_max_kmh),
                xytext=(0, offset_y),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=COR_ROXO,
            )

        # Marcadores do TVM
        if res.pontos_tvm:
            t_tvm = [p.tempo_min for p in res.pontos_tvm]
            v_tvm = [p.velocidade_kmh for p in res.pontos_tvm]
            ax.scatter(
                t_tvm,
                v_tvm,
                color="#16A34A",
                marker="o",
                s=55,
                zorder=6,
                label="Pontos TVM (v(c) = v_méd)",
            )

        y_sup = max(float(np.max(v)), res.limite_kmh) * 1.20
        ax.set_title(f"Velocidade Instantânea v(t) — {res.placa}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Tempo t (min)")
        ax.set_ylabel("Velocidade v(t) (km/h)")
        ax.set_xlim(0.0, res.tempo_total_min)
        ax.set_ylim(0.0, y_sup)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=8, framealpha=0.95)

    def _plotar_velocidade_posicao(
        self, ax, res: ResultadoAnalise, s: np.ndarray, v: np.ndarray, compacto: bool = False
    ) -> None:
        ax.plot(s, v, color="#0F766E", linewidth=2.2, label="Velocidade por posição v(s)")
        ax.axhline(
            res.limite_kmh,
            color="#DC2626",
            linestyle="--",
            linewidth=1.8,
            label=f"Limite ({res.limite_kmh:.0f} km/h)",
        )

        acima = v > res.limite_kmh
        if np.any(acima):
            ax.fill_between(
                s,
                res.limite_kmh,
                v,
                where=acima,
                interpolate=True,
                color="#EF4444",
                alpha=0.30,
                label="Trecho rodoviário em excesso",
            )

        for idx, tr in enumerate(res.trechos_excesso):
            ax.axvspan(tr.pos_inicio_km, tr.pos_fim_km, color="#FCA5A5", alpha=0.18)
            lbl = "Início/Fim de excesso (km)" if idx == 0 else None
            ax.scatter(
                [tr.pos_inicio_km, tr.pos_fim_km],
                [res.limite_kmh, res.limite_kmh],
                color="#991B1B",
                marker="|",
                s=110,
                linewidths=2.2,
                zorder=6,
                label=lbl,
            )

        ax.scatter(
            [res.pos_vmax_km],
            [res.velocidade_max_kmh],
            color=COR_ROXO,
            s=70,
            zorder=7,
            label=f"Pico em km {res.pos_vmax_km:.2f}",
        )

        y_sup = max(float(np.max(v)), res.limite_kmh) * 1.20
        titulo = (
            f"Velocidade x Posição (0–13 km) — {res.placa}"
            if compacto
            else f"Velocidade ao Longo do Percurso (0 a 13 km) — {res.placa}"
        )
        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.set_xlabel("Posição na rodovia s (km)")
        ax.set_ylabel("Velocidade (km/h)")
        ax.set_xlim(0.0, res.distancia_total_km)
        ax.set_ylim(0.0, y_sup)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=8.5, framealpha=0.95)

    def _plotar_aceleracao(
        self, ax, res: ResultadoAnalise, t: np.ndarray, a: np.ndarray
    ) -> None:
        ax.plot(t, a, color=COR_ROXO, linewidth=2.1, label="Aceleração a(t) = v'(t)")
        ax.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.4, label="a(t) = 0 (pontos críticos)")

        maximos = [p for p in res.pontos_criticos if p.classificacao == "Máximo local"]
        minimos = [p for p in res.pontos_criticos if p.classificacao == "Mínimo local"]
        if maximos:
            ax.scatter(
                [p.tempo_min for p in maximos],
                [0.0] * len(maximos),
                color="#DC2626",
                marker="^",
                s=70,
                zorder=6,
                label="Máximo local de v(t) (v'' < 0)",
            )
        if minimos:
            ax.scatter(
                [p.tempo_min for p in minimos],
                [0.0] * len(minimos),
                color="#16A34A",
                marker="v",
                s=70,
                zorder=6,
                label="Mínimo local de v(t) (v'' > 0)",
            )

        ax.set_title(f"Aceleração Instantânea a(t) = v'(t) — {res.placa}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Tempo t (min)")
        ax.set_ylabel("Aceleração (km/h por min)")
        ax.set_xlim(0.0, res.tempo_total_min)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=8.5, framealpha=0.95)

    def _atualizar_graficos(self, res: ResultadoAnalise) -> None:
        t = np.linspace(0.0, res.tempo_total_min, 600)
        s = np.asarray(res.s_func(t), dtype=float)
        v = np.asarray(res.v_func(t), dtype=float)
        a = np.asarray(res.a_func(t), dtype=float)

        # 1. Posição
        fig_pos = self.figuras["posicao"]
        fig_pos.clear()
        ax_pos = fig_pos.add_subplot(111)
        self._plotar_posicao(ax_pos, res, t, s)
        fig_pos.tight_layout()
        self.canvases["posicao"].draw()

        # 2. Velocidade x Tempo
        fig_vel = self.figuras["velocidade"]
        fig_vel.clear()
        ax_vel = fig_vel.add_subplot(111)
        self._plotar_velocidade_tempo(ax_vel, res, t, v)
        fig_vel.tight_layout()
        self.canvases["velocidade"].draw()

        # 3. Velocidade x Posição
        fig_vp = self.figuras["vel_pos"]
        fig_vp.clear()
        ax_vp = fig_vp.add_subplot(111)
        self._plotar_velocidade_posicao(ax_vp, res, s, v)
        fig_vp.tight_layout()
        self.canvases["vel_pos"].draw()

        # 4. Aceleração
        fig_ac = self.figuras["aceleracao"]
        fig_ac.clear()
        ax_ac = fig_ac.add_subplot(111)
        self._plotar_aceleracao(ax_ac, res, t, a)
        fig_ac.tight_layout()
        self.canvases["aceleracao"].draw()

        # 5. Visão geral 2x2
        fig_geral = self.figuras["geral"]
        fig_geral.clear()
        axs = fig_geral.subplots(2, 2)
        self._plotar_posicao(axs[0, 0], res, t, s, compacto=True)
        self._plotar_velocidade_tempo(axs[0, 1], res, t, v, compacto=True)
        self._plotar_velocidade_posicao(axs[1, 0], res, s, v, compacto=True)
        self._plotar_aceleracao(axs[1, 1], res, t, a)
        axs[1, 1].set_title(f"Aceleração a(t) = v'(t) — {res.placa}", fontweight="bold")
        for ax in axs.flat:
            ax.title.set_fontsize(9.2)
            ax.xaxis.label.set_fontsize(8.5)
            ax.yaxis.label.set_fontsize(8.5)
            ax.tick_params(labelsize=8)
            leg = ax.get_legend()
            if leg:
                for txt in leg.get_texts():
                    txt.set_fontsize(6.8)
        fig_geral.tight_layout(pad=2.0)
        self.canvases["geral"].draw()

    def ao_exportar(self) -> None:
        if self.resultado_atual is None:
            messagebox.showwarning(
                "Nada para exportar",
                "Realize primeiro um cálculo antes de exportar o relatório.",
                parent=self.root,
            )
            return

        sugestao = f"relatorio_{self.resultado_atual.placa.replace('-', '')}.pdf"
        caminho = filedialog.asksaveasfilename(
            parent=self.root,
            title="Exportar relatório de análise",
            initialfile=sugestao,
            defaultextension=".pdf",
            filetypes=[("Documento PDF", "*.pdf"), ("Arquivo de texto", "*.txt")],
        )
        if not caminho:
            return

        try:
            if caminho.lower().endswith(".txt"):
                conteudo = gerar_relatorio_texto(self.resultado_atual)
                with open(caminho, "w", encoding="utf-8") as arq:
                    arq.write(conteudo)
            else:
                self._exportar_pdf(caminho, self.resultado_atual)
            messagebox.showinfo(
                "Exportação concluída",
                f"Relatório salvo com sucesso em:\n{caminho}",
                parent=self.root,
            )
        except Exception as err:
            messagebox.showerror(
                "Erro ao exportar",
                f"Não foi possível salvar o relatório: {err}",
                parent=self.root,
            )

    def _exportar_pdf(self, caminho_pdf: str, res: ResultadoAnalise) -> None:
        """Gera relatório PDF com resumo matemático, tabela de excessos e os 4 gráficos."""
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(
            0,
            9,
            _texto_pdf_seguro("Relatório de Fiscalização por Trecho (13 km) - Cálculo 1"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(2)

        pdf.set_font("Courier", "", 8.5)
        relatorio_txt = _texto_pdf_seguro(gerar_relatorio_texto(res))
        for linha in relatorio_txt.splitlines():
            pdf.set_x(pdf.l_margin)
            if not linha.strip():
                pdf.ln(3.5)
            else:
                pdf.multi_cell(pdf.epw, 4.6, linha, new_x="LMARGIN", new_y="NEXT")

        # Salva a figura 2x2 temporariamente e insere na segunda página do PDF
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            caminho_img = tmp.name

        try:
            self.figuras["geral"].savefig(caminho_img, dpi=160, bbox_inches="tight")
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(
                0,
                8,
                _texto_pdf_seguro(f"Gráficos da Análise - Veículo {res.placa}"),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(3)
            pdf.image(caminho_img, x=10, w=190)
            pdf.output(caminho_pdf)
        finally:
            if os.path.exists(caminho_img):
                os.remove(caminho_img)
