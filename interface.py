"""
Interface gráfica desktop (Tkinter/ttk + Pillow + Matplotlib) do sistema
Fiscalização de Velocidade por Trecho.

Apresenta layout moderno com cards e botões arredondados, barras de rolagem
finas estilo navegador, painel de entrada de dados, resumo analítico em KPIs,
tabela de trechos em excesso, abas de gráficos com bordas arredondadas,
inspeção interativa por hover e exportação de relatórios e gráficos em PDF/TXT.
"""

from __future__ import annotations

import os
import pathlib
import re
import sys
import tempfile
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import Callable

import matplotlib as mpl
import numpy as np
from fpdf import FPDF
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.widgets import SubplotTool
from PIL import Image, ImageDraw, ImageTk

from calculo import (
    DISTANCIA_PERCURSO_KM,
    LIMITE_PADRAO_KMH,
    MODO_PERFIL_CONSTANTE,
    MODO_PERFIL_OSCILATORIO,
    NOME_PROGRAMA,
    TITULO_PROGRAMA,
    ResultadoAnalise,
    analisar_percurso,
    analisar_percurso_por_horarios,
    calcular_tempo_travessia,
    descricoes_graficos_relatorio,
    formatar_minutos_para_mmss,
    gerar_relatorio_texto,
)


# Paleta moderna em tons Slate + Azul Cobalto
COR_HEADER_BG = "#0F172A"
COR_HEADER_SUB = "#94A3B8"
COR_HEADER_PILL_BG = "#1E293B"
COR_HEADER_PILL_FG = "#38BDF8"

COR_FUNDO = "#EEF2F7"
COR_CARD = "#FFFFFF"
COR_SURFACE = "#F8FAFC"
COR_BORDA = "#D6E0EC"
COR_BORDA_PLOT = "#CBD5E1"
COR_TEXTO = "#0F172A"
COR_SUBTEXTO = "#475569"
COR_MUTED = "#64748B"

COR_PRIMARIA = "#2563EB"
COR_PRIMARIA_HOVER = "#1D4ED8"
COR_PRIMARIA_PRESS = "#1E40AF"

COR_SEC_BG = "#F8FAFC"
COR_SEC_HOVER = "#EFF6FF"
COR_SEC_PRESS = "#DBEAFE"

COR_VERDE_BG = "#DCFCE7"
COR_VERDE_BORDA = "#86EFAC"
COR_VERDE_FG = "#166534"

COR_VERMELHO_BG = "#FEE2E2"
COR_VERMELHO_BORDA = "#FCA5A5"
COR_VERMELHO_FG = "#991B1B"

COR_AMBAR_BG = "#FEF3C7"
COR_AMBAR_BORDA = "#FCD34D"
COR_AMBAR_FG = "#92400E"

COR_AZUL_CURVA = "#2563EB"
COR_TEAL = "#0F766E"
COR_LARANJA = "#D97706"
COR_ROXO = "#7C3AED"

CHAVES_ABAS_UNICAS = ("posicao", "velocidade", "vel_pos", "aceleracao")

_RE_DECIMAL_PONTO = re.compile(r"(?<=\d)\.(?=\d)")
_RE_MIN_ABREV = re.compile(r"(?<=\d)m\b")


def _fmt_num(valor: float, casas: int = 2) -> str:
    """Formata número decimal no padrão brasileiro (vírgula decimal)."""
    return f"{valor:.{casas}f}".replace(".", ",")


def _fmt_num_compacto(valor: float, max_casas: int = 1) -> str:
    """Formata inteiro sem casas decimais (ex.: 80) ou decimal com vírgula (ex.: 86,7)."""
    arredondado = round(valor, max_casas)
    if abs(arredondado - round(arredondado)) < 10 ** (-max_casas):
        return f"{int(round(arredondado))}"
    return f"{arredondado:.{max_casas}f}".replace(".", ",")


def _formatar_texto_pt_br(texto: str) -> str:
    """Substitui ponto decimal por vírgula e ajusta abreviações 'm' para 'min'."""
    texto = _RE_DECIMAL_PONTO.sub(",", texto)
    return _RE_MIN_ABREV.sub(" min", texto)


def _formatar_digitos_horario(digitos: str) -> str:
    """Formata até 6 dígitos numéricos no padrão hh:mm:ss sem dois-pontos finais pendentes."""
    d = digitos[:6]
    if len(d) <= 2:
        return d
    if len(d) <= 4:
        return f"{d[:2]}:{d[2:]}"
    return f"{d[:2]}:{d[2:4]}:{d[4:]}"


def _indice_cursor_por_digito(texto_formatado: str, qtd_digitos: int) -> int:
    """Retorna o índice do cursor no texto formatado após `qtd_digitos` dígitos."""
    if qtd_digitos <= 0:
        return 0
    cont = 0
    for idx, ch in enumerate(texto_formatado):
        if ch.isdigit():
            cont += 1
            if cont == qtd_digitos:
                return idx + 1
    return len(texto_formatado)


def _formatar_relatorio_txt_pt_br(texto: str, res: ResultadoAnalise) -> str:
    """Formata o relatório TXT para vírgula decimal, 'min' e tabela alinhada."""
    convertido = _RE_DECIMAL_PONTO.sub(",", texto)
    convertido = _RE_MIN_ABREV.sub(" min", convertido)
    if res.trechos_excesso:
        cabecalho_orig = (
            f"{'Trecho':<7} | {'Início (km | min)':<19} | {'Fim (km | min)':<19} | "
            f"{'Duração':<9} | {'Distância':<10} | {'Vel. Máx.':<10}"
        )
        cabecalho_novo = (
            f"{'Trecho':<7} | {'Início (km | min)':<22} | {'Fim (km | min)':<22} | "
            f"{'Duração':<10} | {'Distância':<10} | {'Vel. Máx.':<11}"
        )
        linhas_novas = [
            cabecalho_novo,
            "-" * 95,
        ]
        for idx, tr in enumerate(res.trechos_excesso, start=1):
            ini_str = f"{_fmt_num(tr.pos_inicio_km, 2)} km | {_fmt_num(tr.tempo_inicio_min, 2)} min"
            fim_str = f"{_fmt_num(tr.pos_fim_km, 2)} km | {_fmt_num(tr.tempo_fim_min, 2)} min"
            dur_str = f"{_fmt_num(tr.duracao_min, 2)} min"
            dist_str = f"{_fmt_num(tr.distancia_km, 3)} km"
            vmax_str = f"{_fmt_num(tr.velocidade_max_kmh, 1)} km/h"
            linhas_novas.append(
                f"{idx:<7} | {ini_str:<22} | {fim_str:<22} | {dur_str:<10} | {dist_str:<10} | {vmax_str:<11}"
            )
        bloco_antigo_linhas = [cabecalho_orig, "-" * 84]
        for idx, tr in enumerate(res.trechos_excesso, start=1):
            ini_str = f"{tr.pos_inicio_km:.2f} km | {tr.tempo_inicio_min:.2f}m"
            fim_str = f"{tr.pos_fim_km:.2f} km | {tr.tempo_fim_min:.2f}m"
            dur_str = f"{tr.duracao_min:.2f} min"
            dist_str = f"{tr.distancia_km:.3f} km"
            vmax_str = f"{tr.velocidade_max_kmh:.1f} km/h"
            bloco_antigo_linhas.append(
                f"{idx:<7} | {ini_str:<19} | {fim_str:<19} | {dur_str:<9} | {dist_str:<10} | {vmax_str:<10}"
            )
        bloco_antigo = _RE_MIN_ABREV.sub(" min", _RE_DECIMAL_PONTO.sub(",", "\n".join(bloco_antigo_linhas)))
        convertido = convertido.replace(bloco_antigo, "\n".join(linhas_novas))
    return convertido


class FormatadorDecimalPTBR(mpl.ticker.ScalarFormatter):
    """Formata rótulos numéricos dos eixos do Matplotlib usando vírgula decimal."""

    def __init__(self) -> None:
        super().__init__(useOffset=False, useMathText=False)
        self.set_scientific(False)

    def __call__(self, x, pos=None):
        texto = super().__call__(x, pos)
        return texto.replace(".", ",")


def _caminho_recurso(*partes: str) -> pathlib.Path:
    """Resolve caminho de recursos tanto em execução normal quanto empacotado pelo PyInstaller."""
    base = pathlib.Path(getattr(sys, "_MEIPASS", pathlib.Path(__file__).resolve().parent))
    return base.joinpath(*partes)


def _texto_pdf_seguro(texto: str) -> str:
    """Fallback para fontes padrão Latin-1 do FPDF caso a fonte TTF não esteja disponível."""
    substituicoes = {
        "—": "-",
        "–": "-",
        "∈": "em",
        "≤": "<=",
        "≥": ">=",
        "×": "x",
        "•": "-",
        "²": "^2",
        "▲": "^",
        "✓": "OK",
    }
    for orig, sub in substituicoes.items():
        texto = texto.replace(orig, sub)
    return texto.encode("latin-1", errors="replace").decode("latin-1")


def _renderizar_retangulo_arredondado(
    largura: int,
    altura: int,
    raio: int,
    preenchimento: str,
    borda: str | None = None,
    espessura_borda: int = 1,
    fundo_externo: str = COR_FUNDO,
    escala: int = 2,
) -> ImageTk.PhotoImage:
    """Renderiza um retângulo arredondado com anti-aliasing via Pillow."""
    w = max(4, int(largura))
    h = max(4, int(altura))
    ws = w * escala
    hs = h * escala
    r = min(int(raio * escala), (ws - 2) // 2, (hs - 2) // 2)

    img = Image.new("RGB", (ws, hs), fundo_externo)
    draw = ImageDraw.Draw(img)
    pad = max(1, escala // 2)
    outline_w = espessura_borda * escala if borda else 0
    draw.rounded_rectangle(
        [pad, pad, ws - 1 - pad, hs - 1 - pad],
        radius=max(1, r),
        fill=preenchimento,
        outline=borda,
        width=outline_w,
    )
    img_final = img.resize((w, h), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(img_final)


class CardArredondado(tk.Frame):
    """Contêiner com cantos arredondados suaves e borda discreta para cards da UI."""

    def __init__(
        self,
        parent: tk.Widget,
        *,
        bg_externo: str = COR_FUNDO,
        bg_card: str = COR_CARD,
        cor_borda: str = COR_BORDA,
        raio: int = 14,
        espessura_borda: int = 1,
        padding: tuple[int, int] = (14, 12),
    ) -> None:
        super().__init__(parent, bg=bg_externo, bd=0, highlightthickness=0)
        self._bg_externo = bg_externo
        self._bg_card = bg_card
        self._cor_borda = cor_borda
        self._raio = raio
        self._espessura_borda = espessura_borda
        self._ultimo_tamanho: tuple[int, int] = (0, 0)
        self._photo: ImageTk.PhotoImage | None = None

        self._canvas = tk.Canvas(
            self, bg=bg_externo, highlightthickness=0, bd=0
        )
        self._canvas.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)

        self.conteudo = tk.Frame(self, bg=bg_card, bd=0, highlightthickness=0)
        self.conteudo.pack(
            fill="both", expand=True, padx=padding[0], pady=padding[1]
        )

        tk.Misc.lower(self._canvas)
        self.bind("<Configure>", self._ao_redimensionar)

    def _ao_redimensionar(self, event: tk.Event) -> None:
        tamanho = (event.width, event.height)
        if tamanho == self._ultimo_tamanho or event.width < 8 or event.height < 8:
            return
        self._ultimo_tamanho = tamanho
        self._photo = _renderizar_retangulo_arredondado(
            largura=event.width,
            altura=event.height,
            raio=self._raio,
            preenchimento=self._bg_card,
            borda=self._cor_borda,
            espessura_borda=self._espessura_borda,
            fundo_externo=self._bg_externo,
        )
        self._canvas.delete("bg_card")
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo, tags="bg_card")


class BotaoArredondado(tk.Canvas):
    """Botão estilo pílula/arredondado com estados hover, pressionado e desabilitado."""

    def __init__(
        self,
        parent: tk.Widget,
        *,
        texto: str,
        comando: Callable[[], None],
        bg_externo: str = COR_CARD,
        bg_normal: str = COR_PRIMARIA,
        bg_hover: str = COR_PRIMARIA_HOVER,
        bg_press: str = COR_PRIMARIA_PRESS,
        fg: str = "#FFFFFF",
        cor_borda: str | None = None,
        raio: int = 10,
        altura: int = 36,
        fonte: tuple[str, int, str] = ("Segoe UI", 10, "bold"),
        habilitado: bool = True,
    ) -> None:
        super().__init__(
            parent,
            width=120,
            height=altura,
            bg=bg_externo,
            highlightthickness=0,
            bd=0,
            cursor="hand2" if habilitado else "",
        )
        self._texto = texto
        self._comando = comando
        self._bg_externo = bg_externo
        self._bg_normal = bg_normal
        self._bg_hover = bg_hover
        self._bg_press = bg_press
        self._fg = fg
        self._cor_borda = cor_borda
        self._raio = raio
        self._fonte = fonte
        self._habilitado = habilitado
        self._estado = "normal"
        self._ultimo_render: tuple[int, int, str, str, bool] | None = None
        self._photo: ImageTk.PhotoImage | None = None

        self.bind("<Configure>", lambda _e: self._desenhar())
        self.bind("<Enter>", lambda _e: self._definir_estado("hover"))
        self.bind("<Leave>", lambda _e: self._definir_estado("normal"))
        self.bind("<ButtonPress-1>", lambda _e: self._definir_estado("press"))
        self.bind("<ButtonRelease-1>", self._ao_soltar)

    def definir_habilitado(self, habilitado: bool) -> None:
        self._habilitado = habilitado
        if not habilitado:
            self._estado = "normal"
        self.configure(cursor="hand2" if habilitado else "")
        self._desenhar()

    def _definir_estado(self, estado: str) -> None:
        if not self._habilitado:
            return
        self._estado = estado
        self._desenhar()

    def _ao_soltar(self, event: tk.Event) -> None:
        if not self._habilitado:
            return
        dentro = 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height()
        self._definir_estado("hover" if dentro else "normal")
        if dentro and self._comando:
            self._comando()

    def _desenhar(self) -> None:
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 8 or h < 8:
            return
        chave = (w, h, self._estado, self._texto, self._habilitado)
        if chave == self._ultimo_render:
            return
        self._ultimo_render = chave

        if self._habilitado:
            bg = {
                "normal": self._bg_normal,
                "hover": self._bg_hover,
                "press": self._bg_press,
            }[self._estado]
            fg = self._fg
            borda = self._cor_borda
        else:
            bg = "#F1F5F9"
            fg = "#94A3B8"
            borda = "#E2E8F0"

        self._photo = _renderizar_retangulo_arredondado(
            largura=w,
            altura=h,
            raio=self._raio,
            preenchimento=bg,
            borda=borda,
            espessura_borda=1,
            fundo_externo=self._bg_externo,
        )
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=self._photo)
        self.create_text(
            w // 2,
            h // 2,
            text=self._texto,
            fill=fg,
            font=self._fonte,
        )


class BadgeArredondado(tk.Canvas):
    """Faixa de status arredondada para destacar REGULAR / INFRAÇÃO."""

    def __init__(
        self,
        parent: tk.Widget,
        *,
        texto: str,
        bg_externo: str = COR_CARD,
        bg_badge: str = "#F1F5F9",
        fg: str = COR_SUBTEXTO,
        cor_borda: str = "#CBD5E1",
        raio: int = 10,
        altura: int = 34,
    ) -> None:
        super().__init__(
            parent,
            width=220,
            height=altura,
            bg=bg_externo,
            highlightthickness=0,
            bd=0,
        )
        self._texto = texto
        self._bg_externo = bg_externo
        self._bg_badge = bg_badge
        self._fg = fg
        self._cor_borda = cor_borda
        self._raio = raio
        self._photo: ImageTk.PhotoImage | None = None
        self.bind("<Configure>", lambda _e: self._desenhar())

    def definir_estado(self, texto: str, bg_badge: str, fg: str, cor_borda: str) -> None:
        self._texto = texto
        self._bg_badge = bg_badge
        self._fg = fg
        self._cor_borda = cor_borda
        self._desenhar()

    def _desenhar(self) -> None:
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 10 or h < 8:
            return
        self._photo = _renderizar_retangulo_arredondado(
            largura=w,
            altura=h,
            raio=self._raio,
            preenchimento=self._bg_badge,
            borda=self._cor_borda,
            espessura_borda=1,
            fundo_externo=self._bg_externo,
        )
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=self._photo)
        self.create_text(
            w // 2,
            h // 2,
            text=self._texto,
            fill=self._fg,
            font=("Segoe UI", 9, "bold"),
        )


class BarraRolagemModerna(tk.Canvas):
    """Barra de rolagem vertical fina e arredondada no estilo Google Chrome, sem setas."""

    def __init__(
        self,
        parent: tk.Widget,
        *,
        command: Callable[..., None],
        bg: str = COR_SURFACE,
        cor_thumb: str = "#CBD5E1",
        cor_hover: str = "#94A3B8",
        cor_ativo: str = "#64748B",
        largura: int = 10,
    ) -> None:
        super().__init__(
            parent,
            width=largura,
            height=1,
            bg=bg,
            highlightthickness=0,
            bd=0,
        )
        self._command = command
        self._cor_thumb = cor_thumb
        self._cor_hover = cor_hover
        self._cor_ativo = cor_ativo
        self._first = 0.0
        self._last = 1.0
        self._hover = False
        self._arrastando = False
        self._offset_clique = 0.0
        self._thumb_y0 = 0.0
        self._thumb_y1 = 0.0

        self.bind("<Configure>", lambda _e: self._redesenhar())
        self.bind("<Enter>", self._ao_entrar)
        self.bind("<Leave>", self._ao_sair)
        self.bind("<ButtonPress-1>", self._ao_pressionar)
        self.bind("<B1-Motion>", self._ao_arrastar)
        self.bind("<ButtonRelease-1>", self._ao_soltar)

    def set(self, first: str | float, last: str | float) -> None:
        self._first = max(0.0, min(1.0, float(first)))
        self._last = max(0.0, min(1.0, float(last)))
        self._redesenhar()

    def _ao_entrar(self, _event: tk.Event) -> None:
        self._hover = True
        self._redesenhar()

    def _ao_sair(self, _event: tk.Event) -> None:
        self._hover = False
        self._redesenhar()

    def _ao_pressionar(self, event: tk.Event) -> None:
        if self._first <= 0.0 and self._last >= 1.0:
            return
        h = max(1, self.winfo_height())
        if self._thumb_y0 <= event.y <= self._thumb_y1:
            self._arrastando = True
            self._offset_clique = event.y - self._thumb_y0
        else:
            frac_thumb = max(0.05, self._last - self._first)
            alvo = (event.y / h) - (frac_thumb / 2.0)
            alvo = max(0.0, min(1.0 - frac_thumb, alvo))
            self._command("moveto", str(alvo))
        self._redesenhar()

    def _ao_arrastar(self, event: tk.Event) -> None:
        if not self._arrastando:
            return
        h = max(1, self.winfo_height())
        thumb_h = max(24.0, (self._last - self._first) * h)
        espaco_util = max(1.0, h - thumb_h)
        novo_topo = max(0.0, min(espaco_util, event.y - self._offset_clique))
        frac = (novo_topo / espaco_util) * max(0.0, 1.0 - (self._last - self._first))
        self._command("moveto", str(frac))

    def _ao_soltar(self, _event: tk.Event) -> None:
        self._arrastando = False
        self._redesenhar()

    def _redesenhar(self) -> None:
        self.delete("all")
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 4 or h < 8:
            return

        if self._first <= 0.0 and self._last >= 1.0:
            self._thumb_y0 = 0.0
            self._thumb_y1 = 0.0
            return

        pad_v = 2
        altura_util = max(1, h - 2 * pad_v)
        frac_tam = max(0.04, self._last - self._first)
        thumb_h = max(24.0, frac_tam * altura_util)
        espaco_mov = max(0.0, altura_util - thumb_h)
        denom = max(1e-6, 1.0 - (self._last - self._first))
        progresso = max(0.0, min(1.0, self._first / denom))

        y0 = pad_v + progresso * espaco_mov
        y1 = y0 + thumb_h
        self._thumb_y0 = y0
        self._thumb_y1 = y1

        cor = (
            self._cor_ativo
            if self._arrastando
            else (self._cor_hover if self._hover else self._cor_thumb)
        )
        espessura = max(4, w - 4)
        cx = w / 2.0
        r = espessura / 2.0
        self.create_line(
            cx,
            y0 + r,
            cx,
            max(y0 + r, y1 - r),
            width=espessura,
            capstyle=tk.ROUND,
            fill=cor,
        )


class FerramentaSubplotPT(SubplotTool):
    """Versão em português da ferramenta de configuração de margens e espaçamento."""

    _MAPA_ROTULOS = {
        "left": "Esquerda",
        "bottom": "Inferior",
        "right": "Direita",
        "top": "Superior",
        "wspace": "Espaço horiz.",
        "hspace": "Espaço vert.",
    }

    def __init__(self, targetfig: Figure, toolfig: Figure) -> None:
        super().__init__(targetfig, toolfig)
        toolfig.subplots_adjust(left=0.23, right=0.90)
        toolfig.suptitle("Clique ou arraste os controles para ajustar o gráfico", fontsize=10)
        for slider in self._sliders:
            nome_original = slider.label.get_text()
            slider._param_nome = nome_original
            slider.label.set_text(self._MAPA_ROTULOS.get(nome_original, nome_original))
        self.buttonreset.label.set_text("Restaurar")
        toolfig.canvas.draw_idle()

    def _on_slider_changed(self, _val) -> None:
        self.targetfig.subplots_adjust(
            **{
                getattr(slider, "_param_nome", slider.label.get_text()): slider.val
                for slider in self._sliders
            }
        )
        if self.drawon:
            self.targetfig.canvas.draw()


class BarraFerramentasPT(NavigationToolbar2Tk):
    """Barra de ferramentas do Matplotlib com dicas, diálogos e SubplotTool em português."""

    toolitems = (
        ("Home", "Restaurar visualização original", "home", "home"),
        ("Back", "Voltar para a visualização anterior", "back", "back"),
        ("Forward", "Avançar para a próxima visualização", "forward", "forward"),
        (None, None, None, None),
        (
            "Pan",
            "Mover gráfico (botão esquerdo) / Zoom (botão direito)\nUse x/y para fixar eixo ou CTRL para manter proporção",
            "move",
            "pan",
        ),
        (
            "Zoom",
            "Aproximar região selecionada\nUse x/y para fixar um eixo",
            "zoom_to_rect",
            "zoom",
        ),
        ("Subplots", "Configurar margens e espaçamento", "subplots", "configure_subplots"),
        (None, None, None, None),
        ("Save", "Salvar gráfico como imagem", "filesave", "save_figure"),
    )

    def configure_subplots(self, *args):
        if hasattr(self, "subplot_tool"):
            self.subplot_tool.figure.canvas.manager.show()
            return self.subplot_tool
        with mpl.rc_context({"toolbar": "none"}):
            manager = type(self.canvas).new_manager(Figure(figsize=(6.4, 3.2)), -1)
        manager.set_window_title("Configurar margens e espaçamento")
        tool_fig = manager.canvas.figure
        tool_fig.subplots_adjust(top=0.88)
        self.subplot_tool = FerramentaSubplotPT(self.canvas.figure, tool_fig)
        cid = self.canvas.mpl_connect("close_event", lambda _e: manager.destroy())

        def on_tool_fig_close(_e):
            self.canvas.mpl_disconnect(cid)
            if hasattr(self, "subplot_tool"):
                del self.subplot_tool

        tool_fig.canvas.mpl_connect("close_event", on_tool_fig_close)
        manager.show()
        return self.subplot_tool

    def save_figure(self, *args):
        filetypes = self.canvas.get_supported_filetypes_grouped()
        tk_filetypes = [
            (name, " ".join(f"*.{ext}" for ext in exts))
            for name, exts in sorted(filetypes.items())
        ]
        default_extension = self.canvas.get_default_filetype()
        default_filetype = self.canvas.get_supported_filetypes()[default_extension]
        filetype_variable = tk.StringVar(self.canvas.get_tk_widget(), default_filetype)
        initialdir = os.path.expanduser(mpl.rcParams["savefig.directory"])
        initialfile = pathlib.Path(self.canvas.get_default_filename()).stem

        fname = filedialog.asksaveasfilename(
            master=self.canvas.get_tk_widget().master,
            title="Salvar gráfico",
            filetypes=tk_filetypes,
            defaultextension="",
            initialdir=initialdir,
            initialfile=initialfile,
            typevariable=filetype_variable,
        )
        if fname in ["", ()]:
            return None
        if initialdir != "":
            mpl.rcParams["savefig.directory"] = os.path.dirname(str(fname))
        if pathlib.Path(fname).suffix[1:] != "":
            extension = None
        else:
            extension = filetypes[filetype_variable.get()][0]
        try:
            self.canvas.figure.savefig(fname, format=extension)
            return fname
        except Exception as err:
            messagebox.showerror(
                "Erro ao salvar arquivo",
                str(err),
                parent=self.canvas.get_tk_widget().master,
            )
            return None


@dataclass
class _EstadoHoverGrafico:
    """Mantém estado, dados pré-amostrados e artistas animados de hover de um gráfico."""

    chave: str
    ax: object
    canvas: FigureCanvasTkAgg
    lbl_telemetria: tk.Label | None
    t_arr: np.ndarray | None = None
    s_arr: np.ndarray | None = None
    v_arr: np.ndarray | None = None
    a_arr: np.ndarray | None = None
    bg_cache: object | None = None
    visivel: bool = False
    vline: object | None = None
    hline: object | None = None
    halo: object | None = None
    marker: object | None = None
    tooltip: object | None = None


class AplicacaoRadarCalculo:
    """Aplicação desktop Tkinter do sistema Fiscalização de Velocidade por Trecho."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(NOME_PROGRAMA)
        self.root.geometry("1366x768")
        self.root.minsize(1080, 680)
        self.root.configure(bg=COR_FUNDO)

        self.resultado_atual: ResultadoAnalise | None = None

        # Variáveis dos campos de entrada
        self.var_placa = tk.StringVar()
        self.var_horario_entrada = tk.StringVar()
        self.var_horario_saida = tk.StringVar()
        self.var_tempo_calculado = tk.StringVar(value="—")
        self.var_limite = tk.StringVar(value=f"{LIMITE_PADRAO_KMH:.0f}")

        # Variáveis dos resultados exibidos
        self.var_res_placa = tk.StringVar(value="—")
        self.var_res_dist = tk.StringVar(value=f"{_fmt_num(DISTANCIA_PERCURSO_KM, 2)} km")
        self.var_res_horarios = tk.StringVar(value="—")
        self.var_res_tempo = tk.StringVar(value="—")
        self.var_res_vmed = tk.StringVar(value="—")
        self.var_res_vmax = tk.StringVar(value="—")
        self.var_res_limite = tk.StringVar(value="—")
        self.var_res_dist_exc = tk.StringVar(value="—")
        self.var_res_tempo_exc = tk.StringVar(value="—")
        self.var_res_tvm = tk.StringVar(value="—")
        self.var_res_comp_limite = tk.StringVar(
            value="Informe placa, horários e limite para comparar com o limite da via."
        )

        self.figuras: dict[str, Figure] = {}
        self.canvases: dict[str, FigureCanvasTkAgg] = {}
        self.figuras_scroll: dict[str, Figure] = {}
        self.canvases_scroll: dict[str, FigureCanvasTkAgg] = {}
        self.toolbars: dict[str, NavigationToolbar2Tk] = {}
        self._barras_topo: dict[str, tk.Frame] = {}
        self.lbls_telemetria: dict[str, tk.Label] = {}
        self._hovers: dict[str, _EstadoHoverGrafico] = {}
        self.frames_abas: dict[str, tk.Frame] = {}
        self._botoes_abas: dict[str, tk.Label] = {}
        self._aba_ativa: str = "posicao"
        self._modo_geral: str = "grade"
        self._frames_modo_geral: dict[str, tk.Frame] = {}
        self._botoes_modo_geral: dict[str, tk.Label] = {}
        self._canvas_scroll_geral: tk.Canvas | None = None
        self._lbl_scroll_hint: tk.Label | None = None
        self._lbl_placa_geral: tk.Label | None = None
        self._container_modos_geral: tk.Frame | None = None
        self._toolbar_geral: NavigationToolbar2Tk | None = None
        self._kpi_labels_valor: dict[str, tk.Label] = {}
        self._kpi_labels_titulo: dict[str, tk.Label] = {}
        self._lbl_titulo_excessos: tk.Label | None = None
        self._modo_perfil: str = MODO_PERFIL_OSCILATORIO
        self._botoes_modo_perfil: dict[str, tk.Label] = {}

        self._configurar_estilo()
        self._construir_layout()
        self._desenhar_estado_inicial_graficos()
        self._atualizar_estado_controles_calculo(calculado=False)

        # Atalho Enter para calcular
        self.root.bind("<Return>", lambda _event: self.ao_calcular())
        self.var_horario_entrada.trace_add("write", lambda *_args: self._atualizar_tempo_calculado())
        self.var_horario_saida.trace_add("write", lambda *_args: self._atualizar_tempo_calculado())

    def _configurar_estilo(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=COR_FUNDO, foreground=COR_TEXTO, font=("Segoe UI", 10))
        style.configure("TFrame", background=COR_FUNDO)
        style.configure("Card.TLabel", background=COR_CARD, foreground=COR_TEXTO, font=("Segoe UI", 9))
        style.configure("Muted.TLabel", background=COR_CARD, foreground=COR_MUTED, font=("Segoe UI", 8))
        style.configure("Bold.TLabel", background=COR_CARD, foreground=COR_SUBTEXTO, font=("Segoe UI", 9, "bold"))
        style.configure(
            "Radar.TEntry",
            fieldbackground="#FFFFFF",
            foreground=COR_TEXTO,
            bordercolor="#CBD5E1",
            lightcolor="#CBD5E1",
            darkcolor="#CBD5E1",
            padding=(6, 2),
        )
        style.map(
            "Radar.TEntry",
            bordercolor=[("focus", COR_PRIMARIA)],
            lightcolor=[("focus", COR_PRIMARIA)],
            fieldbackground=[("readonly", COR_SURFACE)],
            foreground=[("readonly", COR_SUBTEXTO)],
        )
        style.configure(
            "Radar.Treeview",
            background="#FFFFFF",
            fieldbackground="#FFFFFF",
            foreground=COR_TEXTO,
            bordercolor=COR_BORDA,
            rowheight=20,
            font=("Segoe UI", 8),
        )
        style.configure(
            "Radar.Treeview.Heading",
            background="#F1F5F9",
            foreground=COR_TEXTO,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
        )
        style.map(
            "Radar.Treeview.Heading",
            background=[("active", "#E2E8F0")],
        )

    def _construir_layout(self) -> None:
        # Cabeçalho superior em destaque
        header = tk.Frame(self.root, bg=COR_HEADER_BG, padx=16, pady=4)
        header.pack(fill="x")

        tk.Label(
            header,
            text=TITULO_PROGRAMA,
            bg=COR_HEADER_BG,
            fg="#FFFFFF",
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w")

        tk.Label(
            header,
            text=(
                "Velocidade média (Teorema do Valor Médio), velocidade instantânea v(t) = s'(t), "
                "pontos críticos e integral de excesso."
            ),
            bg=COR_HEADER_BG,
            fg=COR_HEADER_SUB,
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(1, 0))

        # Faixa de aviso didático sempre visível no rodapé
        rodape = tk.Frame(
            self.root,
            bg="#FEF3C7",
            highlightbackground="#FDE68A",
            highlightthickness=1,
            padx=12,
            pady=3,
        )
        rodape.pack(side="bottom", fill="x")
        tk.Label(
            rodape,
            text=(
                "Aviso: Apenas v_méd > v_limite comprova infração pelo TVM; "
                "o perfil oscilatório é uma simulação didática baseada na placa."
            ),
            bg="#FEF3C7",
            fg="#92400E",
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="center")

        # Área principal em duas colunas com PanedWindow discreto
        paned = tk.PanedWindow(
            self.root,
            orient="horizontal",
            bg=COR_FUNDO,
            sashwidth=6,
            bd=0,
            relief="flat",
        )
        paned.pack(fill="both", expand=True, padx=10, pady=(4, 3))

        painel_esquerdo_wrap = tk.Frame(paned, bg=COR_FUNDO, width=545)
        painel_direito = tk.Frame(paned, bg=COR_FUNDO)
        paned.add(painel_esquerdo_wrap, minsize=530, stretch="never")
        paned.add(painel_direito, minsize=520, stretch="always")

        # Contêiner com rolagem automática para garantir leitura em telas menores (ex.: 1366x768)
        painel_esquerdo_wrap.rowconfigure(0, weight=1)
        painel_esquerdo_wrap.columnconfigure(0, weight=1)
        canvas_esq = tk.Canvas(
            painel_esquerdo_wrap, bg=COR_FUNDO, highlightthickness=0, bd=0
        )
        scroll_esq = BarraRolagemModerna(
            painel_esquerdo_wrap, command=canvas_esq.yview, bg=COR_FUNDO, largura=8
        )
        canvas_esq.configure(yscrollcommand=scroll_esq.set)
        canvas_esq.grid(row=0, column=0, sticky="nsew")
        scroll_esq.grid(row=0, column=1, sticky="ns")

        painel_esquerdo = tk.Frame(canvas_esq, bg=COR_FUNDO)
        win_esq = canvas_esq.create_window((0, 0), window=painel_esquerdo, anchor="nw")

        def _ajustar_scroll_esquerdo(_event=None) -> None:
            w_disp = max(1, canvas_esq.winfo_width())
            h_disp = max(1, canvas_esq.winfo_height())
            h_req = painel_esquerdo.winfo_reqheight()
            canvas_esq.itemconfigure(win_esq, width=w_disp, height=max(h_disp, h_req))
            canvas_esq.configure(scrollregion=(0, 0, w_disp, max(h_disp, h_req)))

        painel_esquerdo.bind("<Configure>", _ajustar_scroll_esquerdo)
        canvas_esq.bind("<Configure>", _ajustar_scroll_esquerdo)

        def _rolar_esquerdo(event: tk.Event) -> None:
            if event.widget in (
                getattr(self, "txt_explicacao", None),
                getattr(self, "tree_excessos", None),
            ):
                return
            if event.delta:
                first, last = canvas_esq.yview()
                if first > 0.0 or last < 1.0:
                    canvas_esq.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas_esq.bind("<MouseWheel>", _rolar_esquerdo)
        painel_esquerdo.bind("<MouseWheel>", _rolar_esquerdo)
        scroll_esq.bind("<MouseWheel>", _rolar_esquerdo)

        self._construir_painel_entrada(painel_esquerdo)
        self._construir_painel_resultados(painel_esquerdo)
        self._construir_painel_graficos(painel_direito)

    def _criar_titulo_card(self, parent: tk.Frame, titulo: str, subtitulo: str = "") -> None:
        topo = tk.Frame(parent, bg=COR_CARD)
        topo.pack(fill="x", pady=(0, 4))

        indicador = tk.Frame(topo, bg=COR_PRIMARIA, width=4, height=16)
        indicador.pack(side="left", fill="y", padx=(0, 8))

        tk.Label(
            topo,
            text=titulo,
            bg=COR_CARD,
            fg=COR_TEXTO,
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")

        if subtitulo:
            tk.Label(
                topo,
                text=subtitulo,
                bg=COR_CARD,
                fg=COR_SUBTEXTO,
                font=("Segoe UI", 8, "bold"),
            ).pack(side="right")

    def _construir_painel_entrada(self, parent: tk.Frame) -> None:
        card = CardArredondado(parent, padding=(11, 4), raio=14)
        card.pack(fill="x", padx=(0, 4), pady=(0, 3))
        box = card.conteudo

        self._criar_titulo_card(box, "Dados de entrada", "Trecho fixo: 13 km")

        form = tk.Frame(box, bg=COR_CARD)
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)

        # Placa
        ttk.Label(form, text="Placa:", style="Bold.TLabel").grid(
            row=0, column=0, sticky="w", pady=0
        )
        self.entry_placa = ttk.Entry(
            form, textvariable=self.var_placa, style="Radar.TEntry", font=("Segoe UI", 9), width=18
        )
        self.entry_placa.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=0)
        self.entry_placa.bind("<KeyRelease>", self._ao_digitar_placa)
        ttk.Label(
            form, text="Ex.: AAA-0000 ou Mercosul AAA0A00", style="Muted.TLabel"
        ).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(0, 1))

        # Horário de entrada e saída (hh:mm:ss, 24h)
        ttk.Label(form, text="Horário de entrada:", style="Bold.TLabel").grid(
            row=2, column=0, sticky="w", pady=0
        )
        self.entry_horario_entrada = ttk.Entry(
            form,
            textvariable=self.var_horario_entrada,
            style="Radar.TEntry",
            font=("Segoe UI", 9),
            width=18,
        )
        self.entry_horario_entrada.grid(row=2, column=1, sticky="ew", padx=(8, 0), pady=(0, 2))
        self._configurar_mascara_horario(self.entry_horario_entrada, self.var_horario_entrada)

        ttk.Label(form, text="Horário de saída:", style="Bold.TLabel").grid(
            row=3, column=0, sticky="w", pady=0
        )
        self.entry_horario_saida = ttk.Entry(
            form,
            textvariable=self.var_horario_saida,
            style="Radar.TEntry",
            font=("Segoe UI", 9),
            width=18,
        )
        self.entry_horario_saida.grid(row=3, column=1, sticky="ew", padx=(8, 0), pady=0)
        self._configurar_mascara_horario(self.entry_horario_saida, self.var_horario_saida)

        ttk.Label(
            form, text="Ex.: 14:30:00", style="Muted.TLabel"
        ).grid(row=4, column=1, sticky="w", padx=(8, 0), pady=(0, 2))

        # Tempo de travessia calculado (somente leitura)
        ttk.Label(form, text="Tempo de travessia:", style="Bold.TLabel").grid(
            row=5, column=0, sticky="w", pady=(0, 2)
        )
        self.entry_tempo_calculado = ttk.Entry(
            form,
            textvariable=self.var_tempo_calculado,
            style="Radar.TEntry",
            font=("Segoe UI", 9),
            width=18,
            state="readonly",
        )
        self.entry_tempo_calculado.grid(row=5, column=1, sticky="ew", padx=(8, 0), pady=(0, 2))

        # Limite da via
        ttk.Label(form, text="Limite (km/h):", style="Bold.TLabel").grid(
            row=6, column=0, sticky="w", pady=(0, 3)
        )
        self.entry_limite = ttk.Entry(
            form, textvariable=self.var_limite, style="Radar.TEntry", font=("Segoe UI", 9), width=18
        )
        self.entry_limite.grid(row=6, column=1, sticky="ew", padx=(8, 0), pady=(0, 3))

        # Botões de ação arredondados
        frame_btns = tk.Frame(box, bg=COR_CARD)
        frame_btns.pack(fill="x")
        frame_btns.columnconfigure(0, weight=3)
        frame_btns.columnconfigure(1, weight=2)

        self.btn_calcular = BotaoArredondado(
            frame_btns,
            texto="Calcular Análise",
            comando=self.ao_calcular,
            bg_normal=COR_PRIMARIA,
            bg_hover=COR_PRIMARIA_HOVER,
            bg_press=COR_PRIMARIA_PRESS,
            fg="#FFFFFF",
            raio=9,
            altura=24,
            fonte=("Segoe UI", 9, "bold"),
        )
        self.btn_calcular.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        self.btn_limpar = BotaoArredondado(
            frame_btns,
            texto="Limpar",
            comando=self.ao_limpar,
            bg_normal=COR_SEC_BG,
            bg_hover=COR_SEC_HOVER,
            bg_press=COR_SEC_PRESS,
            fg=COR_TEXTO,
            cor_borda=COR_BORDA,
            raio=9,
            altura=24,
            fonte=("Segoe UI", 9, "bold"),
        )
        self.btn_limpar.grid(row=0, column=1, sticky="ew", padx=(5, 0))

        self.btn_exportar = BotaoArredondado(
            frame_btns,
            texto="Exportar relatório (PDF/TXT)",
            comando=self.ao_exportar,
            bg_normal=COR_SEC_BG,
            bg_hover=COR_SEC_HOVER,
            bg_press=COR_SEC_PRESS,
            fg=COR_PRIMARIA,
            cor_borda="#BFDBFE",
            raio=9,
            altura=23,
            fonte=("Segoe UI", 8, "bold"),
            habilitado=False,
        )
        self.btn_exportar.grid(row=1, column=0, sticky="ew", padx=(0, 5), pady=(3, 0))

        self.btn_exportar_graficos = BotaoArredondado(
            frame_btns,
            texto="Exportar gráficos (PDF)",
            comando=self.ao_exportar_graficos,
            bg_normal=COR_SEC_BG,
            bg_hover=COR_SEC_HOVER,
            bg_press=COR_SEC_PRESS,
            fg=COR_PRIMARIA,
            cor_borda="#BFDBFE",
            raio=9,
            altura=23,
            fonte=("Segoe UI", 8, "bold"),
            habilitado=False,
        )
        self.btn_exportar_graficos.grid(row=1, column=1, sticky="ew", padx=(5, 0), pady=(3, 0))

    def _criar_kpi_tile(
        self,
        parent: tk.Frame,
        chave: str,
        titulo: str,
        var: tk.StringVar,
        cor_valor: str = COR_TEXTO,
    ) -> tk.Frame:
        tile = tk.Frame(
            parent,
            bg=COR_SURFACE,
            highlightbackground="#E2E8F0",
            highlightthickness=1,
            padx=7,
            pady=2,
        )
        lbl_titulo = tk.Label(
            tile,
            text=titulo,
            bg=COR_SURFACE,
            fg="#334155",
            font=("Segoe UI", 9, "bold"),
        )
        lbl_titulo.pack(anchor="w")
        self._kpi_labels_titulo[chave] = lbl_titulo
        lbl_valor = tk.Label(
            tile,
            textvariable=var,
            bg=COR_SURFACE,
            fg=cor_valor,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        lbl_valor.pack(anchor="w", fill="x")
        self._kpi_labels_valor[chave] = lbl_valor
        return tile

    def _construir_painel_resultados(self, parent: tk.Frame) -> None:
        card = CardArredondado(parent, padding=(11, 4), raio=14)
        card.pack(fill="both", expand=True, padx=(0, 4))
        box = card.conteudo

        self._criar_titulo_card(box, "Dados do percurso", "Resumo analítico")

        # Badge de situação (INFRAÇÃO / REGULAR)
        self.badge_situacao = BadgeArredondado(
            box,
            texto="AGUARDANDO CÁLCULO",
            bg_externo=COR_CARD,
            bg_badge="#F1F5F9",
            fg=COR_SUBTEXTO,
            cor_borda="#CBD5E1",
            raio=9,
            altura=21,
        )
        self.badge_situacao.pack(fill="x", pady=(0, 2))

        # Destaque de comparação com o limite logo abaixo do alerta de situação
        self.lbl_comp_limite = tk.Label(
            box,
            textvariable=self.var_res_comp_limite,
            bg="#F8FAFC",
            fg=COR_SUBTEXTO,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=490,
            padx=7,
            pady=2,
            highlightbackground="#E2E8F0",
            highlightthickness=1,
        )
        self.lbl_comp_limite.pack(fill="x", pady=(0, 3))

        # Grade 2x2 de KPIs principais (neutros por padrão; vermelho só no que passou do limite)
        kpis = tk.Frame(box, bg=COR_CARD)
        kpis.pack(fill="x", pady=(0, 3))
        kpis.columnconfigure(0, weight=1)
        kpis.columnconfigure(1, weight=1)

        self._criar_kpi_tile(kpis, "vmed", "Velocidade média", self.var_res_vmed, COR_TEXTO).grid(
            row=0, column=0, sticky="ew", padx=(0, 3), pady=(0, 3)
        )
        self._criar_kpi_tile(kpis, "vmax", "Velocidade máxima", self.var_res_vmax, COR_TEXTO).grid(
            row=0, column=1, sticky="ew", padx=(3, 0), pady=(0, 3)
        )
        self._criar_kpi_tile(kpis, "dist_exc", "Dist. em excesso", self.var_res_dist_exc, COR_TEXTO).grid(
            row=1, column=0, sticky="ew", padx=(0, 3)
        )
        self._criar_kpi_tile(kpis, "tempo_exc", "Tempo em excesso", self.var_res_tempo_exc, COR_TEXTO).grid(
            row=1, column=1, sticky="ew", padx=(3, 0)
        )

        # Detalhes do percurso com Placa e Limite em linhas separadas
        detalhes = tk.Frame(box, bg=COR_CARD)
        detalhes.pack(fill="x", pady=(0, 3))
        detalhes.columnconfigure(1, weight=1)

        ttk.Label(detalhes, text="Placa:", style="Bold.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(detalhes, textvariable=self.var_res_placa, style="Card.TLabel").grid(
            row=0, column=1, sticky="w", padx=(6, 0)
        )

        ttk.Label(detalhes, text="Limite:", style="Bold.TLabel").grid(
            row=1, column=0, sticky="w"
        )
        ttk.Label(detalhes, textvariable=self.var_res_limite, style="Card.TLabel").grid(
            row=1, column=1, sticky="w", padx=(6, 0)
        )

        ttk.Label(detalhes, text="Horários:", style="Bold.TLabel").grid(
            row=2, column=0, sticky="w"
        )
        ttk.Label(detalhes, textvariable=self.var_res_horarios, style="Card.TLabel").grid(
            row=2, column=1, sticky="w", padx=(6, 0)
        )

        ttk.Label(detalhes, text="Trajeto:", style="Bold.TLabel").grid(
            row=3, column=0, sticky="nw"
        )
        ttk.Label(detalhes, textvariable=self.var_res_tempo, style="Card.TLabel").grid(
            row=3, column=1, sticky="w", padx=(6, 0)
        )

        ttk.Label(detalhes, text="Ponto(s) TVM:", style="Bold.TLabel").grid(
            row=4, column=0, sticky="nw"
        )
        ttk.Label(detalhes, textvariable=self.var_res_tvm, style="Card.TLabel", wraplength=400).grid(
            row=4, column=1, sticky="w", padx=(6, 0)
        )

        # Caixa de explicação matemática do TVM / derivadas
        tk.Label(
            box,
            text="Análise matemática (TVM e Derivadas):",
            bg=COR_CARD,
            fg=COR_SUBTEXTO,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(2, 1))

        frame_txt = tk.Frame(
            box,
            bg=COR_SURFACE,
            highlightbackground=COR_BORDA,
            highlightthickness=1,
        )
        frame_txt.pack(fill="x", pady=(0, 3))
        frame_txt.rowconfigure(0, weight=1)
        frame_txt.columnconfigure(0, weight=1)

        self.txt_explicacao = tk.Text(
            frame_txt,
            width=24,
            height=3,
            wrap="word",
            font=("Segoe UI", 8),
            bg=COR_SURFACE,
            fg=COR_TEXTO,
            relief="flat",
            bd=0,
            padx=6,
            pady=3,
        )
        scroll_txt = BarraRolagemModerna(
            frame_txt, command=self.txt_explicacao.yview, bg=COR_SURFACE
        )
        self.txt_explicacao.configure(yscrollcommand=scroll_txt.set)
        self.txt_explicacao.grid(row=0, column=0, sticky="nsew")
        scroll_txt.grid(row=0, column=1, sticky="ns")
        scroll_txt.bind(
            "<MouseWheel>",
            lambda e: self.txt_explicacao.yview_scroll(int(-1 * (e.delta / 120)), "units"),
        )
        self.txt_explicacao.insert("1.0", "Preencha os dados acima e clique em Calcular Análise.")
        self.txt_explicacao.configure(state="disabled")

        # Tabela de pontos de excesso
        self._lbl_titulo_excessos = tk.Label(
            box,
            text="Pontos de excesso de velocidade:",
            bg=COR_CARD,
            fg=COR_SUBTEXTO,
            font=("Segoe UI", 8, "bold"),
        )
        self._lbl_titulo_excessos.pack(anchor="w", pady=(0, 2))

        frame_tree = tk.Frame(
            box,
            bg="#FFFFFF",
            highlightbackground=COR_BORDA,
            highlightthickness=1,
        )
        frame_tree.pack(fill="both", expand=True)
        frame_tree.rowconfigure(0, weight=1)
        frame_tree.columnconfigure(0, weight=1)

        colunas = ("trecho", "inicio", "fim", "duracao", "distancia", "vmax")
        self.tree_excessos = ttk.Treeview(
            frame_tree, columns=colunas, show="headings", height=2, style="Radar.Treeview"
        )
        cabecalhos = {
            "trecho": "#",
            "inicio": "Início (km | min)",
            "fim": "Fim (km | min)",
            "duracao": "Duração",
            "distancia": "Dist. exc.",
            "vmax": "V. máx.",
        }
        amostras = {
            "trecho": "10",
            "inicio": "12,07 km | 10,00 min",
            "fim": "13,00 km | 10,00 min",
            "duracao": "10,00 min",
            "distancia": "13,000 km",
            "vmax": "263,4 km/h",
        }
        f_cel = tkfont.Font(family="Segoe UI", size=8)
        f_cab = tkfont.Font(family="Segoe UI", size=8, weight="bold")
        for col in colunas:
            w_min = max(f_cab.measure(cabecalhos[col]), f_cel.measure(amostras[col])) + 14
            self.tree_excessos.heading(col, text=cabecalhos[col])
            self.tree_excessos.column(col, width=w_min, minwidth=w_min, anchor="center", stretch=True)

        scroll_y = BarraRolagemModerna(
            frame_tree, command=self.tree_excessos.yview, bg="#FFFFFF"
        )
        self.tree_excessos.configure(yscrollcommand=scroll_y.set)
        self.tree_excessos.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_y.bind(
            "<MouseWheel>",
            lambda e: self.tree_excessos.yview_scroll(int(-1 * (e.delta / 120)), "units"),
        )

    def _construir_painel_graficos(self, parent: tk.Frame) -> None:
        # Barra superior moderna de abas estilo pílula (sem numeração)
        barra_abas = tk.Frame(parent, bg=COR_FUNDO)
        barra_abas.pack(fill="x", pady=(0, 5))

        # Barra de seleção do modo de perfil de velocidade (Constante TVM vs Oscilatório Didático)
        barra_perfil = tk.Frame(
            parent,
            bg=COR_CARD,
            highlightbackground=COR_BORDA,
            highlightthickness=1,
            padx=8,
            pady=4,
        )
        barra_perfil.pack(fill="x", pady=(0, 7))

        tk.Label(
            barra_perfil,
            text="Modo de perfil:",
            bg=COR_CARD,
            fg=COR_SUBTEXTO,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left", padx=(0, 8))

        seletor_perfil = tk.Frame(barra_perfil, bg="#E2E8F0", padx=2, pady=2)
        seletor_perfil.pack(side="left")

        for modo, rotulo in (
            (MODO_PERFIL_CONSTANTE, "Constante (Mínimo TVM)"),
            (MODO_PERFIL_OSCILATORIO, "Oscilatório Simulado (Didático)"),
        ):
            btn_p = tk.Label(
                seletor_perfil,
                text=rotulo,
                font=("Segoe UI", 8, "bold"),
                padx=9,
                pady=3,
                cursor="hand2",
                bd=0,
            )
            btn_p.pack(side="left", padx=1)
            btn_p.bind("<Button-1>", lambda _e, m=modo: self.selecionar_modo_perfil(m))
            self._botoes_modo_perfil[modo] = btn_p

        tk.Label(
            barra_perfil,
            text="v(t) = v_méd vs. simulação didática",
            bg=COR_CARD,
            fg=COR_MUTED,
            font=("Segoe UI", 8),
        ).pack(side="right", padx=(6, 2))

        self._atualizar_estilo_botoes_perfil()

        abas = [
            ("posicao", "Posição s(t)"),
            ("velocidade", "Velocidade v(t)"),
            ("vel_pos", "Vel. × Posição"),
            ("aceleracao", "Aceleração a(t)"),
            ("geral", "Visão Geral"),
        ]

        container_abas = tk.Frame(parent, bg=COR_FUNDO)
        container_abas.pack(fill="both", expand=True)
        container_abas.rowconfigure(0, weight=1)
        container_abas.columnconfigure(0, weight=1)

        for chave, titulo in abas:
            btn = tk.Label(
                barra_abas,
                text=titulo,
                font=("Segoe UI", 9, "bold"),
                padx=10,
                pady=6,
                cursor="hand2",
                bd=0,
            )
            btn.pack(side="left", padx=(0, 5))
            btn.bind("<Button-1>", lambda _e, k=chave: self.selecionar_aba(k))
            btn.bind("<Enter>", lambda _e, k=chave: self._ao_hover_aba(k, True))
            btn.bind("<Leave>", lambda _e, k=chave: self._ao_hover_aba(k, False))
            self._botoes_abas[chave] = btn

            # Cada aba fica dentro de um card arredondado elegante
            frame_aba = tk.Frame(container_abas, bg=COR_FUNDO)
            frame_aba.grid(row=0, column=0, sticky="nsew")
            self.frames_abas[chave] = frame_aba

            card = CardArredondado(frame_aba, padding=(12, 10), raio=16)
            card.pack(fill="both", expand=True)
            box = card.conteudo

            # Barra interna: Toolbar Matplotlib à esquerda + controles à direita
            barra_topo = tk.Frame(box, bg=COR_CARD)
            barra_topo.pack(fill="x", pady=(0, 4))
            self._barras_topo[chave] = barra_topo

            if chave == "geral":
                self._construir_conteudo_aba_geral(box, barra_topo)
                continue

            fig = Figure(figsize=(6.2, 4.4), dpi=100, facecolor=COR_CARD)
            canvas = FigureCanvasTkAgg(fig, master=box)

            toolbar = BarraFerramentasPT(canvas, barra_topo, pack_toolbar=False)
            toolbar.update()
            self._estilizar_toolbar(toolbar)
            toolbar.pack(side="left")

            lbl_telemetria = tk.Label(
                barra_topo,
                text="Passe o mouse no gráfico para ver v(t)",
                bg="#F1F5F9",
                fg=COR_SUBTEXTO,
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=4,
            )
            lbl_telemetria.pack(side="right", padx=(6, 4), pady=2)
            self.lbls_telemetria[chave] = lbl_telemetria

            tk_widget = canvas.get_tk_widget()
            tk_widget.configure(bg=COR_CARD, highlightthickness=0, bd=0)
            tk_widget.pack(side="top", fill="both", expand=True)

            self.figuras[chave] = fig
            self.canvases[chave] = canvas
            self.toolbars[chave] = toolbar

            self._registrar_eventos_hover(chave, fig, canvas)

        self.selecionar_aba("posicao")

    def _construir_conteudo_aba_geral(self, box: tk.Frame, barra_topo: tk.Frame) -> None:
        """Constrói a aba Visão Geral com alternância entre Grade 2x2 e Lista de gráficos."""
        self._lbl_placa_geral = tk.Label(
            box,
            text="",
            bg="#F8FAFC",
            fg=COR_TEXTO,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
            highlightbackground="#E2E8F0",
            highlightthickness=1,
        )

        container_modos = tk.Frame(box, bg=COR_CARD)
        container_modos.pack(fill="both", expand=True)
        container_modos.rowconfigure(0, weight=1)
        container_modos.columnconfigure(0, weight=1)
        self._container_modos_geral = container_modos

        # Opção 1: Grade 2x2 compacta (sem legendas sobrepostas aos gráficos)
        frame_grade = tk.Frame(container_modos, bg=COR_CARD)
        frame_grade.grid(row=0, column=0, sticky="nsew")
        self._frames_modo_geral["grade"] = frame_grade

        fig_geral = Figure(figsize=(6.2, 4.4), dpi=100, facecolor=COR_CARD)
        canvas_geral = FigureCanvasTkAgg(fig_geral, master=frame_grade)
        toolbar_geral = BarraFerramentasPT(canvas_geral, barra_topo, pack_toolbar=False)
        toolbar_geral.update()
        self._estilizar_toolbar(toolbar_geral)
        toolbar_geral.pack(side="left")
        self._toolbar_geral = toolbar_geral

        tk_widget_geral = canvas_geral.get_tk_widget()
        tk_widget_geral.configure(bg=COR_CARD, highlightthickness=0, bd=0)
        tk_widget_geral.pack(fill="both", expand=True)

        self.figuras["geral"] = fig_geral
        self.canvases["geral"] = canvas_geral
        self.toolbars["geral"] = toolbar_geral

        # Dica exibida quando a lista scrollável estiver ativa
        self._lbl_scroll_hint = tk.Label(
            barra_topo,
            text="Role para visualizar cada gráfico com legenda abaixo",
            bg="#F1F5F9",
            fg=COR_SUBTEXTO,
            font=("Segoe UI", 8, "bold"),
            padx=9,
            pady=4,
        )

        # Seletor de modo de visualização à direita da barra superior
        seletor = tk.Frame(barra_topo, bg="#E2E8F0", padx=3, pady=3)
        seletor.pack(side="right", padx=(6, 4), pady=2)

        for modo, rotulo in (("grade", "Grade 2×2"), ("scroll", "Lista de gráficos")):
            btn = tk.Label(
                seletor,
                text=rotulo,
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=3,
                cursor="hand2",
                bd=0,
            )
            btn.pack(side="left", padx=1)
            btn.bind("<Button-1>", lambda _e, m=modo: self.selecionar_modo_geral(m))
            self._botoes_modo_geral[modo] = btn

        # Opção 2: Lista vertical scrollável com legendas abaixo de cada gráfico
        frame_scroll = tk.Frame(container_modos, bg=COR_CARD)
        frame_scroll.grid(row=0, column=0, sticky="nsew")
        frame_scroll.rowconfigure(0, weight=1)
        frame_scroll.columnconfigure(0, weight=1)
        self._frames_modo_geral["scroll"] = frame_scroll

        canvas_scroll = tk.Canvas(
            frame_scroll, bg=COR_SURFACE, highlightthickness=0, bd=0
        )
        scrollbar = BarraRolagemModerna(
            frame_scroll, command=canvas_scroll.yview, bg=COR_SURFACE
        )
        canvas_scroll.configure(yscrollcommand=scrollbar.set)
        canvas_scroll.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        scrollbar.bind("<MouseWheel>", self._ao_rolar_geral)
        self._canvas_scroll_geral = canvas_scroll

        inner_scroll = tk.Frame(canvas_scroll, bg=COR_SURFACE, padx=8, pady=8)
        win_id = canvas_scroll.create_window((0, 0), window=inner_scroll, anchor="nw")

        inner_scroll.bind(
            "<Configure>",
            lambda _e: canvas_scroll.configure(scrollregion=canvas_scroll.bbox("all")),
        )
        canvas_scroll.bind(
            "<Configure>",
            lambda e: canvas_scroll.itemconfigure(win_id, width=e.width),
        )
        canvas_scroll.bind("<MouseWheel>", self._ao_rolar_geral)
        inner_scroll.bind("<MouseWheel>", self._ao_rolar_geral)

        for chave_s in CHAVES_ABAS_UNICAS:
            chave_scroll = f"scroll_{chave_s}"
            subcard = CardArredondado(
                inner_scroll,
                bg_externo=COR_SURFACE,
                bg_card=COR_CARD,
                cor_borda=COR_BORDA,
                raio=14,
                padding=(10, 8),
            )
            subcard.pack(fill="x", pady=(0, 10))
            subcard.bind("<MouseWheel>", self._ao_rolar_geral)
            subcard.conteudo.bind("<MouseWheel>", self._ao_rolar_geral)

            fig_s = Figure(figsize=(6.4, 4.7), dpi=100, facecolor=COR_CARD)
            canvas_s = FigureCanvasTkAgg(fig_s, master=subcard.conteudo)
            widget_s = canvas_s.get_tk_widget()
            widget_s.configure(bg=COR_CARD, highlightthickness=0, bd=0, height=465)
            widget_s.pack(fill="x", expand=True)
            widget_s.bind("<MouseWheel>", self._ao_rolar_geral)

            self.figuras_scroll[chave_scroll] = fig_s
            self.canvases_scroll[chave_scroll] = canvas_s
            self._registrar_eventos_hover(chave_scroll, fig_s, canvas_s)

        self.selecionar_modo_geral("grade")

    def _ao_rolar_geral(self, event: tk.Event) -> None:
        if self._canvas_scroll_geral is not None and event.delta:
            self._canvas_scroll_geral.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _atualizar_estilo_botoes_perfil(self) -> None:
        for modo, btn in self._botoes_modo_perfil.items():
            if modo == self._modo_perfil:
                btn.configure(bg=COR_PRIMARIA, fg="#FFFFFF")
            else:
                btn.configure(bg="#E2E8F0", fg=COR_SUBTEXTO)

    def selecionar_modo_perfil(self, modo: str) -> None:
        """Alterna entre Perfil Constante (Mínimo TVM) e Perfil Oscilatório Simulado (Didático)."""
        if modo not in (MODO_PERFIL_CONSTANTE, MODO_PERFIL_OSCILATORIO):
            return
        if modo == self._modo_perfil and self.resultado_atual is not None:
            return
        self._modo_perfil = modo
        self._atualizar_estilo_botoes_perfil()

        res_atual = self.resultado_atual
        if res_atual is None:
            return

        if res_atual.horario_entrada and res_atual.horario_saida:
            novo_res = analisar_percurso_por_horarios(
                res_atual.placa,
                res_atual.horario_entrada,
                res_atual.horario_saida,
                res_atual.limite_kmh,
                modo_perfil=modo,
            )
        else:
            novo_res = analisar_percurso(
                res_atual.placa,
                res_atual.tempo_total_min,
                res_atual.limite_kmh,
                modo_perfil=modo,
            )
        self.resultado_atual = novo_res
        self._atualizar_painel_resultados(novo_res)
        self._atualizar_graficos(novo_res)

    def selecionar_modo_geral(self, modo: str) -> None:
        """Alterna a visualização da aba Visão Geral entre Grade 2x2 e Lista de gráficos."""
        if modo not in self._frames_modo_geral:
            return
        self._modo_geral = modo
        self._frames_modo_geral[modo].tkraise()
        if modo == "scroll" and self._canvas_scroll_geral is not None:
            self._canvas_scroll_geral.yview_moveto(0.0)

        if self._toolbar_geral is not None and self._lbl_scroll_hint is not None:
            if self.resultado_atual is None:
                self._toolbar_geral.pack_forget()
                self._lbl_scroll_hint.pack_forget()
            elif modo == "grade":
                self._lbl_scroll_hint.pack_forget()
                self._toolbar_geral.pack(side="left")
            else:
                self._toolbar_geral.pack_forget()
                self._lbl_scroll_hint.pack(side="left", pady=2)

        for k, btn in self._botoes_modo_geral.items():
            if k == modo:
                btn.configure(bg=COR_PRIMARIA, fg="#FFFFFF")
            else:
                btn.configure(bg="#E2E8F0", fg=COR_SUBTEXTO)

    def _atualizar_estado_controles_calculo(self, calculado: bool) -> None:
        """Habilita ou oculta barras de ferramentas, dicas e botões de exportação conforme estado."""
        self.btn_exportar.definir_habilitado(calculado)
        self.btn_exportar_graficos.definir_habilitado(calculado)

        for chave in CHAVES_ABAS_UNICAS:
            barra = self._barras_topo.get(chave)
            canvas = self.canvases.get(chave)
            if barra is None or canvas is None:
                continue
            if calculado:
                if not barra.winfo_manager():
                    barra.pack(side="top", fill="x", pady=(0, 4), before=canvas.get_tk_widget())
            else:
                barra.pack_forget()

        if self._lbl_placa_geral is not None and self._container_modos_geral is not None:
            if calculado:
                if not self._lbl_placa_geral.winfo_manager():
                    self._lbl_placa_geral.pack(
                        side="top", fill="x", pady=(0, 6), before=self._container_modos_geral
                    )
            else:
                self._lbl_placa_geral.pack_forget()

        self.selecionar_modo_geral(self._modo_geral)

    def _estilizar_toolbar(self, toolbar: NavigationToolbar2Tk) -> None:
        """Harmoniza a barra de ferramentas Matplotlib e remove largura fixa e rótulo de coordenadas."""
        toolbar.configure(background=COR_CARD, width=1)
        toolbar.pack_propagate(True)
        toolbar.set_message = lambda _msg: None
        for filho in toolbar.winfo_children():
            try:
                filho.configure(background=COR_CARD)
            except tk.TclError:
                pass
            if isinstance(filho, tk.Label):
                filho.configure(text="")
                filho.pack_forget()

    def _ao_hover_aba(self, chave: str, entrando: bool) -> None:
        if chave == self._aba_ativa:
            return
        btn = self._botoes_abas[chave]
        btn.configure(bg="#DBEAFE" if entrando else "#E2E8F0")

    def selecionar_aba(self, chave: str) -> None:
        """Alterna a aba visível e atualiza o destaque visual dos botões de navegação."""
        if chave not in self.frames_abas:
            return
        self._aba_ativa = chave
        self.frames_abas[chave].tkraise()
        for k, btn in self._botoes_abas.items():
            if k == chave:
                btn.configure(bg=COR_PRIMARIA, fg="#FFFFFF")
            else:
                btn.configure(bg="#E2E8F0", fg=COR_SUBTEXTO)

    def _registrar_eventos_hover(
        self, chave: str, fig: Figure, canvas: FigureCanvasTkAgg
    ) -> None:
        canvas.mpl_connect(
            "draw_event", lambda event, c=chave: self._ao_redesenharem_grafico(c, event)
        )
        canvas.mpl_connect(
            "motion_notify_event", lambda event, c=chave: self._ao_mover_mouse_grafico(c, event)
        )
        canvas.mpl_connect(
            "axes_leave_event", lambda _event, c=chave: self._ocultar_hover(c)
        )
        canvas.mpl_connect(
            "figure_leave_event", lambda _event, c=chave: self._ocultar_hover(c)
        )

    def _aplicar_formatadores_eixos(self, ax) -> None:
        """Configura separador decimal com vírgula nos dois eixos do gráfico."""
        ax.xaxis.set_major_formatter(FormatadorDecimalPTBR())
        ax.yaxis.set_major_formatter(FormatadorDecimalPTBR())

    def _estilizar_eixo(self, ax) -> None:
        """Aplica estilo limpo aos eixos sem moldura sobreposta aos números."""
        ax.set_facecolor("#FAFBFD")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(COR_BORDA_PLOT)
            spine.set_linewidth(1.0)
        ax.tick_params(length=4, pad=5, colors=COR_SUBTEXTO)
        ax.grid(True, linestyle=(0, (3, 3)), color=COR_BORDA_PLOT, alpha=0.78, zorder=1)
        self._aplicar_formatadores_eixos(ax)

    def _obter_figura(self, chave: str) -> Figure:
        return self.figuras.get(chave) or self.figuras_scroll[chave]

    def _obter_canvas(self, chave: str) -> FigureCanvasTkAgg:
        return self.canvases.get(chave) or self.canvases_scroll[chave]

    def _preparar_overlay_hover(
        self,
        chave: str,
        ax,
        t: np.ndarray,
        s: np.ndarray,
        v: np.ndarray,
        a: np.ndarray,
    ) -> None:
        """Inicializa os artistas animados usados pelo tooltip interativo de velocidade."""
        canvas = self._obter_canvas(chave)
        lbl = self.lbls_telemetria.get(chave)

        vline = ax.axvline(
            0.0,
            color="#64748B",
            linestyle="--",
            linewidth=1.1,
            alpha=0.65,
            visible=False,
            animated=True,
            zorder=12,
        )
        hline = ax.axhline(
            0.0,
            color="#64748B",
            linestyle=":",
            linewidth=1.0,
            alpha=0.45,
            visible=False,
            animated=True,
            zorder=12,
        )
        (halo,) = ax.plot(
            [0.0],
            [0.0],
            marker="o",
            markersize=14,
            markerfacecolor=COR_PRIMARIA,
            markeredgecolor="none",
            alpha=0.22,
            linestyle="none",
            visible=False,
            animated=True,
            zorder=13,
        )
        (marker,) = ax.plot(
            [0.0],
            [0.0],
            marker="o",
            markersize=7.5,
            markerfacecolor=COR_PRIMARIA,
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.8,
            linestyle="none",
            visible=False,
            animated=True,
            zorder=14,
        )
        tooltip = ax.annotate(
            "",
            xy=(0.0, 0.0),
            xytext=(14, 14),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(
                boxstyle="round,pad=0.55,rounding_size=0.35",
                fc="#0F172A",
                ec="#38BDF8",
                lw=1.3,
                alpha=0.95,
            ),
            visible=False,
            animated=True,
            zorder=20,
        )

        self._hovers[chave] = _EstadoHoverGrafico(
            chave=chave,
            ax=ax,
            canvas=canvas,
            lbl_telemetria=lbl,
            t_arr=t,
            s_arr=s,
            v_arr=v,
            a_arr=a,
            vline=vline,
            hline=hline,
            halo=halo,
            marker=marker,
            tooltip=tooltip,
        )
        if lbl is not None:
            lbl.configure(
                text="Passe o mouse no gráfico para ver v(t)",
                bg="#F1F5F9",
                fg=COR_SUBTEXTO,
            )

    def _ao_redesenharem_grafico(self, chave: str, _event) -> None:
        estado = self._hovers.get(chave)
        if estado is None:
            return
        fig = self._obter_figura(chave)
        estado.bg_cache = estado.canvas.copy_from_bbox(fig.bbox)

    def _ocultar_hover(self, chave: str) -> None:
        estado = self._hovers.get(chave)
        if estado is None or not estado.visivel:
            return
        estado.visivel = False
        for artista in (estado.vline, estado.hline, estado.halo, estado.marker, estado.tooltip):
            if artista is not None:
                artista.set_visible(False)

        if estado.lbl_telemetria is not None:
            estado.lbl_telemetria.configure(
                text="Passe o mouse no gráfico para ver v(t)",
                bg="#F1F5F9",
                fg=COR_SUBTEXTO,
            )

        if estado.bg_cache is not None:
            estado.canvas.restore_region(estado.bg_cache)
            estado.canvas.blit(self._obter_figura(chave).bbox)
        else:
            estado.canvas.draw_idle()

    def _calcular_ponto_hover(
        self, chave: str, x_mouse: float, res: ResultadoAnalise, estado: _EstadoHoverGrafico
    ) -> tuple[float, float, float, float, float]:
        """Retorna (x_plot, y_plot, t_val, s_val, v_val) e a aceleração é obtida via res.a_func."""
        chave_base = chave.removeprefix("scroll_")
        if chave_base == "vel_pos":
            s_alvo = float(np.clip(x_mouse, 0.0, res.distancia_total_km))
            assert estado.s_arr is not None and estado.t_arr is not None
            t_val = float(np.interp(s_alvo, estado.s_arr, estado.t_arr))
            # Refinamento rápido de Newton-Raphson usando s'(t) = v(t)/60 > 0
            for _ in range(2):
                v_km_min = float(res.v_func(t_val)) / 60.0
                if v_km_min > 1e-6:
                    passo = (float(res.s_func(t_val)) - s_alvo) / v_km_min
                    t_val = float(np.clip(t_val - passo, 0.0, res.tempo_total_min))
            s_val = float(res.s_func(t_val))
            v_val = float(res.v_func(t_val))
            return s_val, v_val, t_val, s_val, v_val

        t_val = float(np.clip(x_mouse, 0.0, res.tempo_total_min))
        s_val = float(res.s_func(t_val))
        v_val = float(res.v_func(t_val))
        if chave_base == "posicao":
            return t_val, s_val, t_val, s_val, v_val
        if chave_base == "velocidade":
            return t_val, v_val, t_val, s_val, v_val
        a_val = float(res.a_func(t_val))
        return t_val, a_val, t_val, s_val, v_val

    def _ao_mover_mouse_grafico(self, chave: str, event) -> None:
        res = self.resultado_atual
        estado = self._hovers.get(chave)
        if res is None or estado is None:
            return

        toolbar = self.toolbars.get(chave)
        if toolbar is not None and getattr(toolbar, "mode", ""):
            self._ocultar_hover(chave)
            return

        if event.inaxes is not estado.ax or event.xdata is None or event.ydata is None:
            self._ocultar_hover(chave)
            return

        x_pt, y_pt, t_val, s_val, v_val = self._calcular_ponto_hover(
            chave, float(event.xdata), res, estado
        )
        excesso = v_val > res.limite_kmh
        if excesso and res.infracao:
            cor_ponto = "#EF4444"
            cor_borda_tip = "#F87171"
            status_txt = (
                f"▲ +{_fmt_num(v_val - res.limite_kmh, 1)} km/h acima do limite (infração TVM)"
            )
        elif excesso:
            cor_ponto = "#F59E0B"
            cor_borda_tip = "#FBBF24"
            status_txt = (
                f"▲ +{_fmt_num(v_val - res.limite_kmh, 1)} km/h acima (simulação; sem infração)"
            )
        else:
            cor_ponto = "#2563EB"
            cor_borda_tip = "#38BDF8"
            status_txt = "✓ Dentro do limite"

        linhas_tip = [
            f"Velocidade: {_fmt_num(v_val, 1)} km/h",
            status_txt,
            f"t = {_fmt_num(t_val, 2)} min ({formatar_minutos_para_mmss(t_val)})",
            f"s = {_fmt_num(s_val, 2)} km",
        ]
        if chave.removeprefix("scroll_") == "aceleracao":
            a_val = float(res.a_func(t_val))
            sinal_a = "+" if a_val >= 0 else "-"
            linhas_tip.append(f"a(t) = {sinal_a}{_fmt_num(abs(a_val), 2)} km/h/min")

        # Reposiciona o tooltip automaticamente para nunca sair da área do gráfico
        nx, ny = estado.ax.transLimits.transform((x_pt, y_pt))
        dx, ha = (-14, "right") if nx > 0.50 else (14, "left")
        dy, va = (-14, "top") if ny > 0.62 else (14, "bottom")

        estado.vline.set_xdata([x_pt, x_pt])
        estado.hline.set_ydata([y_pt, y_pt])
        estado.halo.set_data([x_pt], [y_pt])
        estado.halo.set_markerfacecolor(cor_ponto)
        estado.marker.set_data([x_pt], [y_pt])
        estado.marker.set_markerfacecolor(cor_ponto)

        estado.tooltip.xy = (x_pt, y_pt)
        estado.tooltip.set_position((dx, dy))
        estado.tooltip.set_ha(ha)
        estado.tooltip.set_va(va)
        estado.tooltip.set_text("\n".join(linhas_tip))
        estado.tooltip.get_bbox_patch().set_edgecolor(cor_borda_tip)

        for artista in (estado.vline, estado.hline, estado.halo, estado.marker, estado.tooltip):
            artista.set_visible(True)
        estado.visivel = True

        if estado.lbl_telemetria is not None:
            if excesso and res.infracao:
                bg_tel, fg_tel = COR_VERMELHO_BG, COR_VERMELHO_FG
            elif excesso:
                bg_tel, fg_tel = COR_AMBAR_BG, COR_AMBAR_FG
            else:
                bg_tel, fg_tel = "#EFF6FF", COR_PRIMARIA_HOVER
            estado.lbl_telemetria.configure(
                text=f"Vel.: {_fmt_num(v_val, 1)} km/h  •  t = {formatar_minutos_para_mmss(t_val)}  •  km {_fmt_num(s_val, 2)}",
                bg=bg_tel,
                fg=fg_tel,
            )

        if estado.bg_cache is not None:
            estado.canvas.restore_region(estado.bg_cache)
            for artista in (estado.vline, estado.hline, estado.halo, estado.marker, estado.tooltip):
                estado.ax.draw_artist(artista)
            estado.canvas.blit(self._obter_figura(chave).bbox)
        else:
            estado.canvas.draw_idle()

    def _configurar_mascara_horario(self, entry: ttk.Entry, var: tk.StringVar) -> None:
        """Configura máscara automática hh:mm:ss preservando cursor, Backspace e colagem."""
        entry.bind(
            "<KeyPress>",
            lambda event, e=entry, v=var: self._ao_pressionar_tecla_horario(event, e, v),
        )
        entry.bind(
            "<<Paste>>",
            lambda event, e=entry, v=var: self._ao_colar_horario(event, e, v),
        )
        entry.bind(
            "<<Cut>>",
            lambda event, e=entry, v=var: self._ao_recortar_horario(event, e, v),
        )

    def _ao_pressionar_tecla_horario(
        self, event: tk.Event, entry: ttk.Entry, var: tk.StringVar
    ) -> str | None:
        if event.keysym in ("BackSpace", "Delete"):
            text = entry.get()
            if entry.selection_present():
                sel_start = entry.index(tk.SEL_FIRST)
                sel_end = entry.index(tk.SEL_LAST)
                digits_before = sum(1 for c in text[:sel_start] if c.isdigit())
                new_digits = [c for c in (text[:sel_start] + text[sel_end:]) if c.isdigit()]
            else:
                pos = entry.index(tk.INSERT)
                if event.keysym == "BackSpace":
                    if pos == 0:
                        return "break"
                    idx_del = pos - 2 if text[pos - 1] == ":" and pos >= 2 else pos - 1
                    digits_before = sum(1 for c in text[:idx_del] if c.isdigit())
                    new_digits = [c for i, c in enumerate(text) if i != idx_del and c.isdigit()]
                else:
                    if pos >= len(text):
                        return "break"
                    idx_del = pos + 1 if text[pos] == ":" and pos + 1 < len(text) else pos
                    digits_before = sum(1 for c in text[:pos] if c.isdigit())
                    new_digits = [c for i, c in enumerate(text) if i != idx_del and c.isdigit()]

            formatted = _formatar_digitos_horario("".join(new_digits[:6]))
            var.set(formatted)
            entry.icursor(_indice_cursor_por_digito(formatted, digits_before))
            return "break"

        if (event.state & 0x4) or (event.state & 0x20000):
            return None

        if not event.char or ord(event.char) < 32:
            return None

        if not event.char.isdigit():
            return "break"

        text = entry.get()
        if entry.selection_present():
            sel_start = entry.index(tk.SEL_FIRST)
            sel_end = entry.index(tk.SEL_LAST)
            digits_before = sum(1 for c in text[:sel_start] if c.isdigit())
            new_digits = (
                [c for c in text[:sel_start] if c.isdigit()]
                + [event.char]
                + [c for c in text[sel_end:] if c.isdigit()]
            )
        else:
            pos = entry.index(tk.INSERT)
            digits_before = sum(1 for c in text[:pos] if c.isdigit())
            all_digits = [c for c in text if c.isdigit()]
            if len(all_digits) >= 6:
                return "break"
            new_digits = all_digits[:digits_before] + [event.char] + all_digits[digits_before:]

        new_digits = new_digits[:6]
        formatted = _formatar_digitos_horario("".join(new_digits))
        var.set(formatted)
        target_digit = min(digits_before + 1, len(new_digits))
        entry.icursor(_indice_cursor_por_digito(formatted, target_digit))
        return "break"

    def _ao_colar_horario(
        self, _event: tk.Event, entry: ttk.Entry, var: tk.StringVar
    ) -> str:
        try:
            texto_colado = entry.clipboard_get()
        except tk.TclError:
            return "break"

        digitos_colados = [c for c in texto_colado if c.isdigit()]
        if not digitos_colados:
            return "break"

        text = entry.get()
        if entry.selection_present():
            sel_start = entry.index(tk.SEL_FIRST)
            sel_end = entry.index(tk.SEL_LAST)
            digits_before = sum(1 for c in text[:sel_start] if c.isdigit())
            before_list = [c for c in text[:sel_start] if c.isdigit()]
            after_list = [c for c in text[sel_end:] if c.isdigit()]
        else:
            pos = entry.index(tk.INSERT)
            digits_before = sum(1 for c in text[:pos] if c.isdigit())
            all_digits = [c for c in text if c.isdigit()]
            before_list = all_digits[:digits_before]
            after_list = all_digits[digits_before:]

        espaco_disponivel = max(0, 6 - (len(before_list) + len(after_list)))
        inseridos = digitos_colados[:espaco_disponivel]
        new_digits = (before_list + inseridos + after_list)[:6]

        formatted = _formatar_digitos_horario("".join(new_digits))
        var.set(formatted)
        target_digit = min(digits_before + len(inseridos), len(new_digits))
        entry.icursor(_indice_cursor_por_digito(formatted, target_digit))
        return "break"

    def _ao_recortar_horario(
        self, _event: tk.Event, entry: ttk.Entry, var: tk.StringVar
    ) -> str:
        if not entry.selection_present():
            return "break"
        sel_start = entry.index(tk.SEL_FIRST)
        sel_end = entry.index(tk.SEL_LAST)
        text = entry.get()
        entry.clipboard_clear()
        entry.clipboard_append(text[sel_start:sel_end])

        digits_before = sum(1 for c in text[:sel_start] if c.isdigit())
        new_digits = [c for c in (text[:sel_start] + text[sel_end:]) if c.isdigit()]
        formatted = _formatar_digitos_horario("".join(new_digits[:6]))
        var.set(formatted)
        entry.icursor(_indice_cursor_por_digito(formatted, digits_before))
        return "break"

    def _atualizar_tempo_calculado(self) -> None:
        """Atualiza o campo somente leitura com o tempo de travessia calculado em tempo real."""
        entrada = self.var_horario_entrada.get().strip()
        saida = self.var_horario_saida.get().strip()
        if not entrada or not saida:
            self.var_tempo_calculado.set("—")
            return
        try:
            _, _, tempo_min = calcular_tempo_travessia(entrada, saida)
        except ValueError:
            self.var_tempo_calculado.set("—")
            return
        self.var_tempo_calculado.set(
            f"{_fmt_num(tempo_min, 2)} min ({formatar_minutos_para_mmss(tempo_min)})"
        )

    def _ao_digitar_placa(self, _event: tk.Event) -> None:
        atual = self.var_placa.get()
        maiuscula = atual.upper()
        if atual != maiuscula:
            pos = self.entry_placa.index(tk.INSERT)
            self.var_placa.set(maiuscula)
            self.entry_placa.icursor(pos)

    def _desenhar_estado_inicial_graficos(self) -> None:
        mensagens = {
            "posicao": "Posição s(t) em km\nInforme placa e horários para gerar o gráfico.",
            "velocidade": "Velocidade instantânea v(t) em km/h\nInforme placa e horários para gerar o gráfico.",
            "vel_pos": "Velocidade em função da posição (0 a 13 km)\nInforme placa e horários para gerar o gráfico.",
            "aceleracao": "Aceleração a(t) = v'(t)\nInforme placa e horários para gerar o gráfico.",
            "geral": "Visão geral dos 4 gráficos do trajeto\nInforme placa e horários e clique em Calcular Análise.",
        }
        self._hovers.clear()
        for chave, fig in self.figuras.items():
            fig.clear()
            ax = fig.add_subplot(111)
            if chave in CHAVES_ABAS_UNICAS:
                self._estilizar_eixo(ax)
                ax.grid(False)
            else:
                ax.set_facecolor(COR_SURFACE)
                for spine in ax.spines.values():
                    spine.set_color(COR_BORDA)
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
            fig.tight_layout(pad=1.6)
            self.canvases[chave].draw()

            if chave in self.lbls_telemetria:
                self.lbls_telemetria[chave].configure(
                    text="Passe o mouse no gráfico para ver v(t)",
                    bg="#F1F5F9",
                    fg=COR_SUBTEXTO,
                )

        for chave_s, fig_s in self.figuras_scroll.items():
            chave_base = chave_s.removeprefix("scroll_")
            fig_s.clear()
            ax_s = fig_s.add_subplot(111)
            self._estilizar_eixo(ax_s)
            ax_s.grid(False)
            ax_s.text(
                0.5,
                0.5,
                mensagens[chave_base],
                ha="center",
                va="center",
                fontsize=10.5,
                color=COR_SUBTEXTO,
                transform=ax_s.transAxes,
            )
            ax_s.set_xticks([])
            ax_s.set_yticks([])
            fig_s.tight_layout(pad=1.6)
            self.canvases_scroll[chave_s].draw()

    def carregar_cenario(
        self,
        placa: str,
        horario_entrada: str,
        horario_saida: str,
        limite: str = "80",
        modo_perfil: str | None = None,
    ) -> ResultadoAnalise:
        """Preenche os campos e executa o cálculo programaticamente (útil para testes/capturas)."""
        if modo_perfil is not None and modo_perfil in (MODO_PERFIL_CONSTANTE, MODO_PERFIL_OSCILATORIO):
            self._modo_perfil = modo_perfil
            self._atualizar_estilo_botoes_perfil()
        self.var_placa.set(placa.upper())
        self.var_horario_entrada.set(horario_entrada)
        self.var_horario_saida.set(horario_saida)
        self.var_limite.set(limite)
        resultado = analisar_percurso_por_horarios(
            placa,
            horario_entrada,
            horario_saida,
            limite,
            modo_perfil=self._modo_perfil,
        )
        self.resultado_atual = resultado
        self._atualizar_tempo_calculado()
        self._atualizar_estado_controles_calculo(calculado=True)
        self._atualizar_painel_resultados(resultado)
        self._atualizar_graficos(resultado)
        self.root.update_idletasks()
        return resultado

    def ao_calcular(self) -> None:
        try:
            resultado = analisar_percurso_por_horarios(
                self.var_placa.get(),
                self.var_horario_entrada.get(),
                self.var_horario_saida.get(),
                self.var_limite.get(),
                modo_perfil=self._modo_perfil,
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

        # Atualiza os campos já normalizados
        self.var_placa.set(resultado.placa)
        if resultado.horario_entrada:
            self.var_horario_entrada.set(resultado.horario_entrada)
        if resultado.horario_saida:
            self.var_horario_saida.set(resultado.horario_saida)
        self._atualizar_tempo_calculado()
        self.resultado_atual = resultado
        self._atualizar_estado_controles_calculo(calculado=True)
        self._atualizar_painel_resultados(resultado)
        self._atualizar_graficos(resultado)

    def ao_limpar(self) -> None:
        self.resultado_atual = None
        self.var_placa.set("")
        self.var_horario_entrada.set("")
        self.var_horario_saida.set("")
        self.var_tempo_calculado.set("—")
        self.var_limite.set(f"{LIMITE_PADRAO_KMH:.0f}")

        self.var_res_placa.set("—")
        self.var_res_horarios.set("—")
        self.var_res_tempo.set("—")
        self.var_res_vmed.set("—")
        self.var_res_vmax.set("—")
        self.var_res_limite.set("—")
        self.var_res_dist_exc.set("—")
        self.var_res_tempo_exc.set("—")
        self.var_res_tvm.set("—")
        self.var_res_comp_limite.set(
            "Informe placa, horários e limite para comparar com o limite da via."
        )
        self.lbl_comp_limite.configure(
            bg="#F8FAFC", fg=COR_SUBTEXTO, highlightbackground="#E2E8F0"
        )
        for lbl_kpi in self._kpi_labels_valor.values():
            lbl_kpi.configure(fg=COR_TEXTO)
        if "vmax" in self._kpi_labels_titulo:
            self._kpi_labels_titulo["vmax"].configure(text="Velocidade máxima")
        if "dist_exc" in self._kpi_labels_titulo:
            self._kpi_labels_titulo["dist_exc"].configure(text="Dist. em excesso")
        if "tempo_exc" in self._kpi_labels_titulo:
            self._kpi_labels_titulo["tempo_exc"].configure(text="Tempo em excesso")
        if self._lbl_titulo_excessos is not None:
            self._lbl_titulo_excessos.configure(text="Pontos de excesso de velocidade:")

        if self._lbl_placa_geral is not None:
            self._lbl_placa_geral.configure(text="")

        self.badge_situacao.definir_estado(
            "AGUARDANDO CÁLCULO", "#F1F5F9", COR_SUBTEXTO, "#CBD5E1"
        )

        self.txt_explicacao.configure(state="normal")
        self.txt_explicacao.delete("1.0", tk.END)
        self.txt_explicacao.insert("1.0", "Preencha os dados acima e clique em Calcular Análise.")
        self.txt_explicacao.yview_moveto(0.0)
        self.txt_explicacao.configure(state="disabled")

        for item in self.tree_excessos.get_children():
            self.tree_excessos.delete(item)

        self._atualizar_estado_controles_calculo(calculado=False)
        self._desenhar_estado_inicial_graficos()
        self.entry_placa.focus_set()

    def _atualizar_painel_resultados(self, res: ResultadoAnalise) -> None:
        self.var_res_placa.set(f"{res.placa} ({res.formato_placa})")
        self.var_res_dist.set(f"{_fmt_num(res.distancia_total_km, 2)} km")
        if res.horario_entrada and res.horario_saida:
            self.var_res_horarios.set(
                f"Entrada: {res.horario_entrada}  •  Saída: {res.horario_saida}"
            )
        else:
            self.var_res_horarios.set("—")
        self.var_res_tempo.set(
            f"{_fmt_num(res.distancia_total_km, 2)} km em {_fmt_num(res.tempo_total_min, 2)} min "
            f"({formatar_minutos_para_mmss(res.tempo_total_min)})"
        )
        self.var_res_vmed.set(f"{_fmt_num(res.velocidade_media_kmh, 2)} km/h")
        if res.modo_perfil == MODO_PERFIL_CONSTANTE:
            self.var_res_vmax.set(f"{_fmt_num(res.velocidade_max_kmh, 2)} km/h (constante)")
        else:
            self.var_res_vmax.set(
                f"{_fmt_num(res.velocidade_max_kmh, 2)} km/h (t = {_fmt_num(res.tempo_vmax_min, 2)} min)"
            )
        self.var_res_limite.set(f"{_fmt_num(res.limite_kmh, 1)} km/h")

        vmed_s = _fmt_num_compacto(res.velocidade_media_kmh)
        lim_s = _fmt_num_compacto(res.limite_kmh)
        vmax_s = _fmt_num_compacto(res.velocidade_max_kmh)

        if res.infracao:
            diff_s = _fmt_num_compacto(res.velocidade_media_kmh - res.limite_kmh)
            self.var_res_comp_limite.set(
                f"{vmed_s} km/h de média ({diff_s} km/h acima do limite de {lim_s}) — infração comprovada pelo TVM"
            )
            self.lbl_comp_limite.configure(
                bg="#FEF2F2", fg=COR_VERMELHO_FG, highlightbackground=COR_VERMELHO_BORDA
            )
        elif res.trechos_excesso:
            n_trechos = len(res.trechos_excesso)
            self.var_res_comp_limite.set(
                f"Média de {vmed_s} km/h dentro do limite de {lim_s} — sem infração TVM "
                f"(picos de {vmax_s} km/h em {n_trechos} trecho(s) são apenas simulação didática)"
            )
            self.lbl_comp_limite.configure(
                bg=COR_AMBAR_BG, fg=COR_AMBAR_FG, highlightbackground=COR_AMBAR_BORDA
            )
        else:
            diff_val = abs(res.limite_kmh - res.velocidade_media_kmh)
            if diff_val < 1e-6:
                self.var_res_comp_limite.set(
                    f"{vmed_s} km/h de média, igual ao limite de {lim_s} — sem infração comprovada pelo TVM"
                )
            else:
                diff_s = _fmt_num_compacto(diff_val)
                self.var_res_comp_limite.set(
                    f"{vmed_s} km/h de média, {diff_s} km/h abaixo do limite de {lim_s} — sem infração comprovada"
                )
            self.lbl_comp_limite.configure(
                bg="#F0FDF4", fg=COR_VERDE_FG, highlightbackground=COR_VERDE_BORDA
            )

        # Títulos e cores dos KPIs: vermelho somente para excesso comprovado (v_méd > v_limite);
        # âmbar apenas quando há excesso hipotético na simulação didática com v_méd <= v_limite.
        if res.modo_perfil == MODO_PERFIL_CONSTANTE:
            self._kpi_labels_titulo["vmax"].configure(text="Velocidade constante")
        elif res.infracao:
            self._kpi_labels_titulo["vmax"].configure(text="Vel. máx. (simulada)")
        else:
            self._kpi_labels_titulo["vmax"].configure(text="Vel. máx. (simulada)")

        if res.infracao:
            self._kpi_labels_titulo["dist_exc"].configure(text="Dist. em excesso")
            self._kpi_labels_titulo["tempo_exc"].configure(text="Tempo em excesso")
        elif res.trechos_excesso:
            self._kpi_labels_titulo["dist_exc"].configure(text="Dist. exc. (simulada)")
            self._kpi_labels_titulo["tempo_exc"].configure(text="Tempo exc. (simulado)")
        else:
            self._kpi_labels_titulo["dist_exc"].configure(text="Dist. em excesso")
            self._kpi_labels_titulo["tempo_exc"].configure(text="Tempo em excesso")

        self._kpi_labels_valor["vmed"].configure(
            fg=COR_VERMELHO_FG if res.infracao else COR_TEXTO
        )
        self._kpi_labels_valor["vmax"].configure(
            fg=(
                COR_VERMELHO_FG
                if res.infracao
                else (COR_LARANJA if res.velocidade_max_kmh > res.limite_kmh else COR_TEXTO)
            )
        )
        cor_exc_kpi = (
            COR_VERMELHO_FG
            if res.infracao
            else (COR_LARANJA if res.distancia_excesso_km > 0.0 else COR_TEXTO)
        )
        self._kpi_labels_valor["dist_exc"].configure(fg=cor_exc_kpi)
        self._kpi_labels_valor["tempo_exc"].configure(fg=cor_exc_kpi)

        perfil_rotulo_geral = (
            "Perfil Constante (Mínimo TVM)"
            if res.modo_perfil == MODO_PERFIL_CONSTANTE
            else "Perfil Oscilatório Simulado (Didático)"
        )
        if self._lbl_placa_geral is not None:
            self._lbl_placa_geral.configure(
                text=f"Veículo: {res.placa} ({res.formato_placa})  •  Limite: {lim_s} km/h  •  {perfil_rotulo_geral}"
            )

        if res.infracao:
            self.badge_situacao.definir_estado(
                "INFRAÇÃO COMPROVADA (TVM)",
                COR_VERMELHO_BG,
                COR_VERMELHO_FG,
                COR_VERMELHO_BORDA,
            )
        else:
            self.badge_situacao.definir_estado(
                "REGULAR / SEM INFRAÇÃO COMPROVADA",
                COR_VERDE_BG,
                COR_VERDE_FG,
                COR_VERDE_BORDA,
            )

        if res.trechos_excesso:
            self.var_res_dist_exc.set(
                f"{_fmt_num(res.distancia_excesso_km, 3)} km ({_fmt_num(res.percentual_excesso, 1)}%)"
            )
            self.var_res_tempo_exc.set(
                f"{_fmt_num(res.tempo_excesso_min, 2)} min ({formatar_minutos_para_mmss(res.tempo_excesso_min)})"
            )
        else:
            self.var_res_dist_exc.set("0,000 km (0,0%)")
            self.var_res_tempo_exc.set("0,00 min (00:00)")

        if self._lbl_titulo_excessos is not None:
            if res.infracao:
                self._lbl_titulo_excessos.configure(
                    text="Trechos acima do limite (infração comprovada TVM):"
                )
            elif res.trechos_excesso:
                self._lbl_titulo_excessos.configure(
                    text="Trechos hipotéticos na simulação (sem infração TVM):"
                )
            else:
                self._lbl_titulo_excessos.configure(text="Pontos de excesso de velocidade:")

        if res.modo_perfil == MODO_PERFIL_CONSTANTE:
            self.var_res_tvm.set(
                f"Todo c ∈ (0, {_fmt_num(res.tempo_total_min, 2)}) min "
                f"(ex.: c = {_fmt_num(res.tempo_total_min / 2.0, 2)} min)"
            )
        else:
            pontos_str = "; ".join(
                f"c = {_fmt_num(p.tempo_min, 2)} min (km {_fmt_num(p.posicao_km, 2)})"
                for p in res.pontos_tvm
            )
            self.var_res_tvm.set(pontos_str or "—")

        self.txt_explicacao.configure(state="normal")
        self.txt_explicacao.delete("1.0", tk.END)
        self.txt_explicacao.insert("1.0", _formatar_texto_pt_br(res.explicacao_calculo))
        self.txt_explicacao.yview_moveto(0.0)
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
                        f"{_fmt_num(tr.pos_inicio_km, 2)} km | {_fmt_num(tr.tempo_inicio_min, 2)} min",
                        f"{_fmt_num(tr.pos_fim_km, 2)} km | {_fmt_num(tr.tempo_fim_min, 2)} min",
                        f"{_fmt_num(tr.duracao_min, 2)} min",
                        f"{_fmt_num(tr.distancia_km, 3)} km",
                        f"{_fmt_num(tr.velocidade_max_kmh, 1)} km/h",
                    ),
                )
        else:
            self.tree_excessos.insert(
                "",
                "end",
                values=("—", "Sem excesso", "Sem excesso", "0,00 min", "0,000 km", "—"),
            )

    def _aplicar_legenda(
        self,
        ax,
        posicao_legenda: str,
        *,
        loc_padrao: str = "best",
        fontsize: float = 8.5,
    ) -> None:
        """Posiciona a legenda dentro do gráfico, abaixo dele ou a omite."""
        if posicao_legenda == "oculta":
            return
        if posicao_legenda == "abaixo":
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.20),
                ncol=2,
                fontsize=8.0,
                framealpha=0.98,
                facecolor="#FFFFFF",
                edgecolor=COR_BORDA,
            )
            return
        ax.legend(
            loc=loc_padrao,
            fontsize=fontsize,
            framealpha=0.95,
            facecolor="#FFFFFF",
            edgecolor=COR_BORDA,
        )

    def _plotar_posicao(
        self,
        ax,
        res: ResultadoAnalise,
        t: np.ndarray,
        s: np.ndarray,
        compacto: bool = False,
        posicao_legenda: str = "padrao",
        incluir_placa_titulo: bool = True,
    ) -> None:
        eh_constante = res.modo_perfil == MODO_PERFIL_CONSTANTE
        lbl_curva = (
            f"Posição s(t) — Perfil constante (v_méd = {_fmt_num(res.velocidade_media_kmh, 1)} km/h)"
            if eh_constante
            else "Posição simulada s(t)"
        )
        ax.plot(t, s, color=COR_AZUL_CURVA, linewidth=2.4, label=lbl_curva)
        if not eh_constante:
            ax.plot(
                [0.0, res.tempo_total_min],
                [0.0, res.distancia_total_km],
                linestyle="--",
                color=COR_LARANJA,
                linewidth=1.8,
                label=f"Reta secante / Perfil constante (v_méd = {_fmt_num(res.velocidade_media_kmh, 1)} km/h)",
            )

        inclinacao_km_min = res.velocidade_media_kmh / 60.0
        span = 0.14 * res.tempo_total_min
        for idx, pt in enumerate(res.pontos_tvm):
            t_tang = np.array(
                [max(0.0, pt.tempo_min - span), min(res.tempo_total_min, pt.tempo_min + span)]
            )
            s_tang = pt.posicao_km + inclinacao_km_min * (t_tang - pt.tempo_min)
            if eh_constante:
                lbl_tang = None
                lbl_pt = "TVM: s'(c) = v_méd para todo c ∈ (0, T)" if idx == 0 else None
            else:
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
                texto_anot = (
                    f"∀ c ∈ (0, T)\nex.: c = {_fmt_num(pt.tempo_min, 2)} min"
                    if eh_constante
                    else f"c = {_fmt_num(pt.tempo_min, 2)} min\n({_fmt_num(pt.posicao_km, 2)} km)"
                )
                ax.annotate(
                    texto_anot,
                    xy=(pt.tempo_min, pt.posicao_km),
                    xytext=(8, -18),
                    textcoords="offset points",
                    fontsize=8,
                    color="#14532D",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#DCFCE7", ec="#16A34A", alpha=0.92),
                )

        titulo_base = "Posição s(t) e TVM" if compacto else "Posição s(t) e Teorema do Valor Médio"
        if eh_constante and not compacto:
            titulo_base = "Posição s(t) — Perfil Constante (TVM)"
        titulo = f"{titulo_base} — {res.placa}" if incluir_placa_titulo else titulo_base
        ax.set_title(titulo, fontsize=11.5, fontweight="bold", color=COR_TEXTO, pad=12)
        ax.set_xlabel("Tempo t (min)", color=COR_SUBTEXTO, labelpad=6)
        ax.set_ylabel("Posição s(t) (km)", color=COR_SUBTEXTO, labelpad=6)
        ax.set_xlim(0.0, res.tempo_total_min)
        ax.set_ylim(0.0, res.distancia_total_km * 1.05)
        self._aplicar_legenda(ax, posicao_legenda, loc_padrao="upper left", fontsize=8.5)

    def _plotar_velocidade_tempo(
        self,
        ax,
        res: ResultadoAnalise,
        t: np.ndarray,
        v: np.ndarray,
        compacto: bool = False,
        posicao_legenda: str = "padrao",
        incluir_placa_titulo: bool = True,
    ) -> None:
        eh_constante = res.modo_perfil == MODO_PERFIL_CONSTANTE
        lbl_vel = (
            "Perfil constante v(t) = v_méd (mínimo TVM)"
            if eh_constante
            else "Velocidade simulada v(t) = 60·s'(t)"
        )
        ax.plot(t, v, color=COR_AZUL_CURVA, linewidth=2.4, label=lbl_vel)
        ax.axhline(
            res.limite_kmh,
            color="#DC2626",
            linestyle="--",
            linewidth=1.8,
            label=f"Limite da via ({_fmt_num_compacto(res.limite_kmh)} km/h)",
        )
        if not eh_constante:
            ax.axhline(
                res.velocidade_media_kmh,
                color=COR_LARANJA,
                linestyle=":",
                linewidth=1.8,
                label=f"Velocidade média ({_fmt_num(res.velocidade_media_kmh, 1)} km/h)",
            )

        acima = v > res.limite_kmh
        if np.any(acima):
            if res.infracao:
                cor_fill = "#EF4444"
                alpha_fill = 0.24
                lbl_fill = (
                    "Excesso comprovado em todo o trecho (v_méd > limite)"
                    if eh_constante
                    else "Excesso comprovado (TVM: v_méd > limite)"
                )
            else:
                cor_fill = "#F59E0B"
                alpha_fill = 0.22
                lbl_fill = "Excesso hipotético (simulação didática; v_méd ≤ limite)"
            ax.fill_between(
                t,
                res.limite_kmh,
                v,
                where=acima,
                interpolate=True,
                color=cor_fill,
                alpha=alpha_fill,
                label=lbl_fill,
            )

        if res.cruzamentos_limite_min:
            t_cruz = np.array(res.cruzamentos_limite_min)
            v_cruz = np.full_like(t_cruz, res.limite_kmh)
            cor_cruz = "#B91C1C" if res.infracao else "#B45309"
            lbl_cruz = (
                "Cruzamentos v(t) = limite"
                if res.infracao
                else "Cruzamentos simulados v(t) = limite"
            )
            ax.scatter(
                t_cruz,
                v_cruz,
                color=cor_cruz,
                marker="X",
                s=65,
                zorder=6,
                label=lbl_cruz,
            )

        if not eh_constante:
            ax.scatter(
                [res.tempo_vmax_min],
                [res.velocidade_max_kmh],
                color=COR_ROXO,
                edgecolor="#FFFFFF",
                s=80 if not compacto else 50,
                zorder=7,
                label=f"Máximo simulado: {_fmt_num(res.velocidade_max_kmh, 1)} km/h",
            )
            if not compacto:
                offset_y = -24 if res.velocidade_max_kmh < res.limite_kmh * 0.96 else 10
                ax.annotate(
                    f"Máx. sim.: {_fmt_num(res.velocidade_max_kmh, 1)} km/h\n(t = {_fmt_num(res.tempo_vmax_min, 2)} min)",
                    xy=(res.tempo_vmax_min, res.velocidade_max_kmh),
                    xytext=(0, offset_y),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=COR_ROXO,
                    fontweight="bold",
                )

        if res.pontos_tvm:
            t_tvm = [p.tempo_min for p in res.pontos_tvm]
            v_tvm = [p.velocidade_kmh for p in res.pontos_tvm]
            lbl_tvm = (
                "TVM: v(c) = v_méd ∀ c ∈ (0, T)"
                if eh_constante
                else "Pontos TVM (v(c) = v_méd)"
            )
            ax.scatter(
                t_tvm,
                v_tvm,
                color="#16A34A",
                edgecolor="#FFFFFF",
                marker="o",
                s=60,
                zorder=6,
                label=lbl_tvm,
            )

        y_sup = max(float(np.max(v)), res.limite_kmh) * 1.24
        if eh_constante:
            titulo_base = (
                "Velocidade Constante v(t) = v_méd"
                if compacto
                else "Velocidade Constante v(t) = v_méd (Mínimo Garantido pelo TVM)"
            )
        else:
            titulo_base = (
                "Velocidade Instantânea v(t)"
                if compacto
                else "Velocidade Simulada v(t) — Análise Didática"
            )
        titulo = f"{titulo_base} — {res.placa}" if incluir_placa_titulo else titulo_base
        ax.set_title(
            titulo,
            fontsize=11.5,
            fontweight="bold",
            color=COR_TEXTO,
            pad=12,
        )
        ax.set_xlabel("Tempo t (min)", color=COR_SUBTEXTO, labelpad=6)
        ax.set_ylabel("Velocidade v(t) (km/h)", color=COR_SUBTEXTO, labelpad=6)
        ax.set_xlim(0.0, res.tempo_total_min)
        ax.set_ylim(0.0, y_sup)
        self._aplicar_legenda(ax, posicao_legenda, loc_padrao="best", fontsize=8.0)

    def _plotar_velocidade_posicao(
        self,
        ax,
        res: ResultadoAnalise,
        s: np.ndarray,
        v: np.ndarray,
        compacto: bool = False,
        posicao_legenda: str = "padrao",
        incluir_placa_titulo: bool = True,
    ) -> None:
        eh_constante = res.modo_perfil == MODO_PERFIL_CONSTANTE
        lbl_curva = (
            f"Perfil constante v(s) = {_fmt_num(res.velocidade_media_kmh, 1)} km/h"
            if eh_constante
            else "Velocidade simulada por posição v(s)"
        )
        ax.plot(s, v, color=COR_TEAL, linewidth=2.4, label=lbl_curva)
        ax.axhline(
            res.limite_kmh,
            color="#DC2626",
            linestyle="--",
            linewidth=1.8,
            label=f"Limite ({_fmt_num_compacto(res.limite_kmh)} km/h)",
        )

        acima = v > res.limite_kmh
        if np.any(acima):
            if res.infracao:
                cor_fill = "#EF4444"
                cor_span = "#FCA5A5"
                cor_mark = "#991B1B"
                lbl_fill = "Excesso comprovado (TVM: v_méd > limite)"
                lbl_mark = "Início/Fim de excesso (km)"
            else:
                cor_fill = "#F59E0B"
                cor_span = "#FDE68A"
                cor_mark = "#B45309"
                lbl_fill = "Excesso hipotético (simulação; sem infração)"
                lbl_mark = "Início/Fim hipotético (km)"
            ax.fill_between(
                s,
                res.limite_kmh,
                v,
                where=acima,
                interpolate=True,
                color=cor_fill,
                alpha=0.25,
                label=lbl_fill,
            )

            for idx, tr in enumerate(res.trechos_excesso):
                ax.axvspan(tr.pos_inicio_km, tr.pos_fim_km, color=cor_span, alpha=0.16)
                lbl = lbl_mark if idx == 0 else None
                ax.scatter(
                    [tr.pos_inicio_km, tr.pos_fim_km],
                    [res.limite_kmh, res.limite_kmh],
                    color=cor_mark,
                    marker="|",
                    s=110,
                    linewidths=2.2,
                    zorder=6,
                    label=lbl,
                )

        if not eh_constante:
            ax.scatter(
                [res.pos_vmax_km],
                [res.velocidade_max_kmh],
                color=COR_ROXO,
                edgecolor="#FFFFFF",
                s=75,
                zorder=7,
                label=f"Pico simulado em km {_fmt_num(res.pos_vmax_km, 2)}",
            )

        y_sup = max(float(np.max(v)), res.limite_kmh) * 1.22
        if eh_constante:
            titulo_base = (
                "Velocidade × Posição (Constante)"
                if compacto
                else "Velocidade Constante ao Longo do Percurso (0 a 13 km)"
            )
        else:
            titulo_base = (
                "Velocidade × Posição (0–13 km)"
                if compacto
                else "Velocidade Simulada ao Longo do Percurso (0 a 13 km)"
            )
        titulo = f"{titulo_base} — {res.placa}" if incluir_placa_titulo else titulo_base
        ax.set_title(titulo, fontsize=11.5, fontweight="bold", color=COR_TEXTO, pad=12)
        ax.set_xlabel("Posição na rodovia s (km)", color=COR_SUBTEXTO, labelpad=6)
        ax.set_ylabel("Velocidade (km/h)", color=COR_SUBTEXTO, labelpad=6)
        ax.set_xlim(0.0, res.distancia_total_km)
        ax.set_ylim(0.0, y_sup)
        self._aplicar_legenda(ax, posicao_legenda, loc_padrao="best", fontsize=8.5)

    def _plotar_aceleracao(
        self,
        ax,
        res: ResultadoAnalise,
        t: np.ndarray,
        a: np.ndarray,
        compacto: bool = False,
        posicao_legenda: str = "padrao",
        incluir_placa_titulo: bool = True,
    ) -> None:
        eh_constante = res.modo_perfil == MODO_PERFIL_CONSTANTE
        if eh_constante:
            ax.plot(
                t,
                a,
                color=COR_ROXO,
                linewidth=2.4,
                label="Aceleração a(t) = v'(t) = 0 (velocidade constante)",
            )
            ax.set_ylim(-5.0, 5.0)
        else:
            ax.plot(t, a, color=COR_ROXO, linewidth=2.2, label="Aceleração simulada a(t) = v'(t)")
            ax.axhline(
                0.0, color="#64748B", linestyle="--", linewidth=1.4, label="a(t) = 0 (pontos críticos)"
            )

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

        if eh_constante:
            titulo_base = "Aceleração a(t) = 0 (Constante)" if compacto else "Aceleração a(t) = 0 — Perfil Constante"
        else:
            titulo_base = "Aceleração a(t) = v'(t)" if compacto else "Aceleração Simulada a(t) = v'(t)"
        titulo = f"{titulo_base} — {res.placa}" if incluir_placa_titulo else titulo_base
        ax.set_title(
            titulo,
            fontsize=11.5,
            fontweight="bold",
            color=COR_TEXTO,
            pad=12,
        )
        ax.set_xlabel("Tempo t (min)", color=COR_SUBTEXTO, labelpad=6)
        ax.set_ylabel("Aceleração (km/h por min)", color=COR_SUBTEXTO, labelpad=6)
        ax.set_xlim(0.0, res.tempo_total_min)
        self._aplicar_legenda(ax, posicao_legenda, loc_padrao="best", fontsize=8.5)

    def _atualizar_graficos(self, res: ResultadoAnalise) -> None:
        t = np.linspace(0.0, res.tempo_total_min, 900)
        s = np.asarray(res.s_func(t), dtype=float)
        v = np.asarray(res.v_func(t), dtype=float)
        a = np.asarray(res.a_func(t), dtype=float)

        configuracoes_individuais = [
            ("posicao", lambda ax, leg="padrao": self._plotar_posicao(ax, res, t, s, posicao_legenda=leg, incluir_placa_titulo=True)),
            ("velocidade", lambda ax, leg="padrao": self._plotar_velocidade_tempo(ax, res, t, v, posicao_legenda=leg, incluir_placa_titulo=True)),
            ("vel_pos", lambda ax, leg="padrao": self._plotar_velocidade_posicao(ax, res, s, v, posicao_legenda=leg, incluir_placa_titulo=True)),
            ("aceleracao", lambda ax, leg="padrao": self._plotar_aceleracao(ax, res, t, a, posicao_legenda=leg, incluir_placa_titulo=True)),
        ]

        # Abas 1 a 4 (gráficos individuais com eixos limpos + hover)
        for chave, plot_fn in configuracoes_individuais:
            fig = self.figuras[chave]
            fig.clear()
            ax = fig.add_subplot(111)
            self._estilizar_eixo(ax)
            plot_fn(ax, "padrao")
            self._preparar_overlay_hover(chave, ax, t, s, v, a)
            fig.tight_layout(pad=1.6)
            self.canvases[chave].draw()

        # Visão Geral — Opção 1: Grade 2x2 compacta (sem legendas sobre os gráficos, sem placa nos títulos)
        fig_geral = self.figuras["geral"]
        fig_geral.clear()
        axs = fig_geral.subplots(2, 2)
        self._plotar_posicao(
            axs[0, 0], res, t, s, compacto=True, posicao_legenda="oculta", incluir_placa_titulo=False
        )
        self._plotar_velocidade_tempo(
            axs[0, 1], res, t, v, compacto=True, posicao_legenda="oculta", incluir_placa_titulo=False
        )
        self._plotar_velocidade_posicao(
            axs[1, 0], res, s, v, compacto=True, posicao_legenda="oculta", incluir_placa_titulo=False
        )
        self._plotar_aceleracao(
            axs[1, 1], res, t, a, compacto=True, posicao_legenda="oculta", incluir_placa_titulo=False
        )
        for ax in axs.flat:
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.title.set_fontsize(9.4)
            ax.xaxis.label.set_fontsize(8.5)
            ax.yaxis.label.set_fontsize(8.5)
            ax.tick_params(labelsize=8)
            self._aplicar_formatadores_eixos(ax)
        fig_geral.tight_layout(pad=2.0)
        self.canvases["geral"].draw()

        # Visão Geral — Opção 2: Lista de gráficos com legendas abaixo de cada gráfico, sem placa nos títulos
        configuracoes_geral = [
            ("posicao", lambda ax, leg="abaixo": self._plotar_posicao(ax, res, t, s, posicao_legenda=leg, incluir_placa_titulo=False)),
            ("velocidade", lambda ax, leg="abaixo": self._plotar_velocidade_tempo(ax, res, t, v, posicao_legenda=leg, incluir_placa_titulo=False)),
            ("vel_pos", lambda ax, leg="abaixo": self._plotar_velocidade_posicao(ax, res, s, v, posicao_legenda=leg, incluir_placa_titulo=False)),
            ("aceleracao", lambda ax, leg="abaixo": self._plotar_aceleracao(ax, res, t, a, posicao_legenda=leg, incluir_placa_titulo=False)),
        ]
        for chave, plot_fn in configuracoes_geral:
            chave_scroll = f"scroll_{chave}"
            fig_s = self.figuras_scroll[chave_scroll]
            fig_s.clear()
            ax_s = fig_s.add_subplot(111)
            self._estilizar_eixo(ax_s)
            plot_fn(ax_s, "abaixo")
            self._preparar_overlay_hover(chave_scroll, ax_s, t, s, v, a)
            fig_s.tight_layout(pad=1.5)
            self.canvases_scroll[chave_scroll].draw()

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
                conteudo = _formatar_relatorio_txt_pt_br(
                    gerar_relatorio_texto(self.resultado_atual), self.resultado_atual
                )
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

    def ao_exportar_graficos(self) -> None:
        if self.resultado_atual is None:
            messagebox.showwarning(
                "Nada para exportar",
                "Realize primeiro um cálculo antes de exportar os gráficos.",
                parent=self.root,
            )
            return

        sugestao = f"graficos_{self.resultado_atual.placa.replace('-', '')}.pdf"
        caminho = filedialog.asksaveasfilename(
            parent=self.root,
            title="Exportar gráficos em PDF",
            initialfile=sugestao,
            defaultextension=".pdf",
            filetypes=[("Documento PDF", "*.pdf")],
        )
        if not caminho:
            return

        try:
            self._exportar_graficos_pdf(caminho, self.resultado_atual)
            messagebox.showinfo(
                "Exportação concluída",
                f"Gráficos salvos com sucesso em:\n{caminho}",
                parent=self.root,
            )
        except Exception as err:
            messagebox.showerror(
                "Erro ao exportar gráficos",
                f"Não foi possível salvar o PDF dos gráficos: {err}",
                parent=self.root,
            )

    def _registrar_fonte_pdf(self, pdf: FPDF) -> tuple[str, bool]:
        """Registra a fonte TTF Lato (licença livre OFL) para suporte completo a acentos."""
        reg = _caminho_recurso("fonts", "Lato-Regular.ttf")
        bold = _caminho_recurso("fonts", "Lato-Bold.ttf")
        ital = _caminho_recurso("fonts", "Lato-Italic.ttf")
        if reg.exists() and bold.exists() and ital.exists():
            pdf.add_font("Lato", style="", fname=str(reg))
            pdf.add_font("Lato", style="B", fname=str(bold))
            pdf.add_font("Lato", style="I", fname=str(ital))
            return "Lato", True
        return "Helvetica", False

    def _txt_pdf(self, texto: str, usa_unicode: bool) -> str:
        if usa_unicode:
            return texto.replace("∈", "em")
        return _texto_pdf_seguro(texto)

    def _salvar_imagens_graficos_temp(self) -> list[tuple[str, str]]:
        """Gera arquivos PNG temporários dos 4 gráficos individuais sem overlays de hover."""
        arquivos: list[tuple[str, str]] = []
        for chave in CHAVES_ABAS_UNICAS:
            self._ocultar_hover(chave)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                caminho_img = tmp.name
            self.figuras[chave].savefig(
                caminho_img, dpi=180, bbox_inches="tight", facecolor="#FFFFFF"
            )
            arquivos.append((chave, caminho_img))
        return arquivos

    def _exportar_graficos_pdf(self, caminho_pdf: str, res: ResultadoAnalise) -> None:
        """Gera um PDF em paisagem contendo apenas os quatro gráficos, um por página."""
        pdf = FPDF(orientation="L", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=False)
        imagens = self._salvar_imagens_graficos_temp()
        try:
            margem = 12.0
            disp_w = pdf.w - 2 * margem
            disp_h = pdf.h - 2 * margem
            for _chave, caminho_img in imagens:
                pdf.add_page()
                with Image.open(caminho_img) as im:
                    px_w, px_h = im.size
                escala = min(disp_w / max(1, px_w), disp_h / max(1, px_h))
                w_mm = px_w * escala
                h_mm = px_h * escala
                x_mm = (pdf.w - w_mm) / 2.0
                y_mm = (pdf.h - h_mm) / 2.0
                pdf.image(caminho_img, x=x_mm, y=y_mm, w=w_mm, h=h_mm)
            pdf.output(caminho_pdf)
        finally:
            for _chave, caminho_img in imagens:
                if os.path.exists(caminho_img):
                    os.remove(caminho_img)

    def _exportar_pdf(self, caminho_pdf: str, res: ResultadoAnalise) -> None:
        """Gera relatório PDF acessível ao público leigo, com fonte Lato, tabela e gráficos legendados."""
        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=15)
        fonte, usa_unicode = self._registrar_fonte_pdf(pdf)
        txt = lambda s: self._txt_pdf(s, usa_unicode)

        def secao_titulo(titulo: str) -> None:
            pdf.ln(3)
            pdf.set_font(fonte, "B", 12)
            pdf.set_text_color(29, 78, 216)
            pdf.cell(0, 7.5, txt(titulo), new_x="LMARGIN", new_y="NEXT")
            y_linha = pdf.get_y()
            pdf.set_draw_color(203, 213, 225)
            pdf.line(pdf.l_margin, y_linha, pdf.w - pdf.r_margin, y_linha)
            pdf.ln(2.5)
            pdf.set_text_color(15, 23, 42)

        pdf.add_page()

        # Cabeçalho estilizado do relatório
        pdf.set_fill_color(15, 23, 42)
        pdf.rect(pdf.l_margin, pdf.get_y(), pdf.epw, 20, style="F")
        pdf.set_xy(pdf.l_margin + 5, pdf.get_y() + 3.5)
        pdf.set_font(fonte, "B", 15)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(0, 7, txt(TITULO_PROGRAMA), new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin + 5)
        pdf.set_font(fonte, "", 9.5)
        pdf.set_text_color(148, 163, 184)
        pdf.cell(
            0,
            5.5,
            txt(f"Relatório de Análise de Trajeto  •  Veículo {res.placa} ({res.formato_placa})"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(6)
        pdf.set_text_color(15, 23, 42)

        # 1. Resumo da Análise (linguagem simples para leigos)
        secao_titulo("1. Resumo da Análise")

        if res.infracao:
            pdf.set_fill_color(254, 226, 226)
            pdf.set_draw_color(252, 165, 165)
            pdf.set_text_color(153, 27, 27)
            status_banner = "INFRAÇÃO COMPROVADA (TVM) — Velocidade média acima do limite da via."
        else:
            pdf.set_fill_color(220, 252, 231)
            pdf.set_draw_color(134, 239, 172)
            pdf.set_text_color(22, 101, 52)
            status_banner = "REGULAR / SEM INFRAÇÃO COMPROVADA — Velocidade média dentro do limite da via."

        pdf.set_font(fonte, "B", 10)
        pdf.cell(pdf.epw, 9, txt(f"  {status_banner}"), border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
        pdf.set_text_color(15, 23, 42)

        tempo_mmss = formatar_minutos_para_mmss(res.tempo_total_min)
        tempo_exc_mmss = formatar_minutos_para_mmss(res.tempo_excesso_min)
        eh_constante = res.modo_perfil == MODO_PERFIL_CONSTANTE
        nome_perfil_pdf = (
            "Perfil Constante (Mínimo garantido pelo TVM: v(t) = v_méd)"
            if eh_constante
            else "Perfil Oscilatório Simulado (Didático)"
        )

        if res.infracao:
            if eh_constante:
                frase_excessos = (
                    f"Pelo Teorema do Valor Médio, como v_méd > v_limite, a infração é comprovada. "
                    f"No perfil constante, todo o trajeto de {_fmt_num(res.distancia_excesso_km, 3)} km "
                    f"(100,0%) durante {_fmt_num(res.tempo_excesso_min, 2)} min ({tempo_exc_mmss}) ocorre acima do limite."
                )
            else:
                frase_excessos = (
                    f"Pelo Teorema do Valor Médio, como v_méd > v_limite, a infração é comprovada. "
                    f"Na simulação oscilatória didática, foram estimados {len(res.trechos_excesso)} trecho(s) acima do limite, "
                    f"somando {_fmt_num(res.distancia_excesso_km, 3)} km ({_fmt_num(res.percentual_excesso, 1)}% do percurso) "
                    f"durante {_fmt_num(res.tempo_excesso_min, 2)} min ({tempo_exc_mmss})."
                )
        elif res.trechos_excesso:
            frase_excessos = (
                f"Não há infração comprovada pelo TVM, pois v_méd ≤ v_limite (existem infinitas trajetórias "
                f"compatíveis, inclusive velocidade constante igual a v_méd). Apenas na simulação oscilatória didática "
                f"surgiram {len(res.trechos_excesso)} trecho(s) hipotético(s) acima do limite, somando "
                f"{_fmt_num(res.distancia_excesso_km, 3)} km ({_fmt_num(res.percentual_excesso, 1)}%) durante "
                f"{_fmt_num(res.tempo_excesso_min, 2)} min ({tempo_exc_mmss}) — sem comprovação de infração."
            )
        else:
            frase_excessos = (
                "Em nenhum ponto do percurso a velocidade ultrapassou o limite estabelecido para a via."
            )

        if res.horario_entrada and res.horario_saida:
            texto_inicio_resumo = (
                f"O veículo de placa {res.placa} entrou no trecho às {res.horario_entrada}, "
                f"saiu às {res.horario_saida} e percorreu os {_fmt_num(res.distancia_total_km, 2)} km "
                f"monitorados em {_fmt_num(res.tempo_total_min, 2)} minutos ({tempo_mmss}). "
                f"O limite permitido na via é de {_fmt_num(res.limite_kmh, 1)} km/h. "
                f"Modo visualizado: {nome_perfil_pdf}."
            )
        else:
            texto_inicio_resumo = (
                f"O veículo de placa {res.placa} percorreu os {_fmt_num(res.distancia_total_km, 2)} km do trecho "
                f"monitorado em {_fmt_num(res.tempo_total_min, 2)} minutos ({tempo_mmss}). O limite permitido na via "
                f"é de {_fmt_num(res.limite_kmh, 1)} km/h. Modo visualizado: {nome_perfil_pdf}."
            )

        frase_velocidades = (
            f"A velocidade média registrada no trajeto foi de {_fmt_num(res.velocidade_media_kmh, 2)} km/h "
            f"(mantida constante em todo o percurso no modo selecionado)."
            if eh_constante
            else (
                f"A velocidade média registrada no trajeto foi de {_fmt_num(res.velocidade_media_kmh, 2)} km/h, "
                f"enquanto a curva didática simulada atingiu pico hipotético de {_fmt_num(res.velocidade_max_kmh, 2)} km/h "
                f"(por volta de {_fmt_num(res.tempo_vmax_min, 2)} min, próximo ao km {_fmt_num(res.pos_vmax_km, 2)})."
            )
        )

        resumo_paragrafos = [
            texto_inicio_resumo,
            frase_velocidades,
            frase_excessos,
        ]
        pdf.set_font(fonte, "", 10)
        for paragrafo in resumo_paragrafos:
            pdf.multi_cell(pdf.epw, 5.5, txt(paragrafo), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)

        # Quadro rápido de indicadores
        pdf.ln(1)
        col_w = pdf.epw / 4.0
        indicadores = [
            ("Placa", res.placa),
            ("Vel. Média", f"{_fmt_num(res.velocidade_media_kmh, 2)} km/h"),
            (
                "Vel. Constante" if eh_constante else "Vel. Máx. (Sim.)",
                f"{_fmt_num(res.velocidade_max_kmh, 2)} km/h",
            ),
            ("Limite da Via", f"{_fmt_num(res.limite_kmh, 1)} km/h"),
        ]
        y_cards = pdf.get_y()
        for idx, (rotulo, valor) in enumerate(indicadores):
            x_c = pdf.l_margin + idx * col_w
            pdf.set_fill_color(248, 250, 252)
            pdf.set_draw_color(214, 224, 236)
            pdf.rect(x_c + 1, y_cards, col_w - 2, 14, style="DF")
            pdf.set_xy(x_c + 3, y_cards + 2)
            pdf.set_font(fonte, "", 8)
            pdf.set_text_color(100, 116, 139)
            pdf.cell(col_w - 6, 4, txt(rotulo))
            pdf.set_xy(x_c + 3, y_cards + 7)
            pdf.set_font(fonte, "B", 10)
            pdf.set_text_color(15, 23, 42)
            pdf.cell(col_w - 6, 5, txt(valor))
        pdf.set_xy(pdf.l_margin, y_cards + 17)

        # 2. Tabela de Trechos acima do limite
        if res.infracao:
            secao_titulo("2. Trechos Acima do Limite (Infração Comprovada via TVM)")
        elif res.trechos_excesso:
            secao_titulo("2. Trechos Hipotéticos na Simulação Didática (Sem Infração TVM)")
        else:
            secao_titulo("2. Trechos com Excesso de Velocidade")
        if res.trechos_excesso:
            larguras_col = [12.0, 44.0, 44.0, 26.0, 27.0, 27.0]
            cabecalhos_tab = [
                "#",
                "Início (km | min)",
                "Fim (km | min)",
                "Duração",
                "Distância",
                "Vel. Máx.",
            ]
            pdf.set_fill_color(241, 245, 249)
            pdf.set_draw_color(203, 213, 225)
            pdf.set_font(fonte, "B", 9)
            for w_c, cab in zip(larguras_col, cabecalhos_tab):
                pdf.cell(w_c, 7.5, txt(cab), border=1, fill=True, align="C")
            pdf.ln()

            pdf.set_font(fonte, "", 9)
            for idx, tr in enumerate(res.trechos_excesso, start=1):
                fill_row = idx % 2 == 0
                pdf.set_fill_color(248, 250, 252) if fill_row else pdf.set_fill_color(255, 255, 255)
                valores = [
                    str(idx),
                    f"{_fmt_num(tr.pos_inicio_km, 2)} km | {_fmt_num(tr.tempo_inicio_min, 2)} min",
                    f"{_fmt_num(tr.pos_fim_km, 2)} km | {_fmt_num(tr.tempo_fim_min, 2)} min",
                    f"{_fmt_num(tr.duracao_min, 2)} min",
                    f"{_fmt_num(tr.distancia_km, 3)} km",
                    f"{_fmt_num(tr.velocidade_max_kmh, 1)} km/h",
                ]
                for w_c, val in zip(larguras_col, valores):
                    pdf.cell(w_c, 7, txt(val), border=1, fill=fill_row, align="C")
                pdf.ln()
        else:
            pdf.set_font(fonte, "I", 10)
            pdf.set_text_color(71, 85, 105)
            pdf.multi_cell(
                pdf.epw,
                6,
                txt("Nenhum trecho excedeu o limite de velocidade permitido."),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.set_text_color(15, 23, 42)

        # 3. Gráficos da Análise com legenda curta explicativa abaixo de cada gráfico
        imagens = self._salvar_imagens_graficos_temp()
        descricoes = descricoes_graficos_relatorio(res)
        try:
            for idx_par in range(0, len(imagens), 2):
                pdf.add_page()
                if idx_par == 0:
                    secao_titulo("3. Gráficos da Análise")
                for offset in range(2):
                    pos = idx_par + offset
                    if pos >= len(imagens):
                        break
                    _chave, caminho_img = imagens[pos]
                    titulo_g, legenda_g = descricoes[pos]
                    with Image.open(caminho_img) as im:
                        px_w, px_h = im.size
                    max_w = 158.0
                    max_h = 88.0
                    escala = min(max_w / max(1, px_w), max_h / max(1, px_h))
                    w_mm = px_w * escala
                    h_mm = px_h * escala
                    x_mm = (pdf.w - w_mm) / 2.0

                    pdf.image(caminho_img, x=x_mm, y=pdf.get_y(), w=w_mm, h=h_mm)
                    pdf.set_y(pdf.get_y() + h_mm + 2)
                    pdf.set_font(fonte, "B", 9.5)
                    pdf.set_text_color(15, 23, 42)
                    pdf.cell(0, 5, txt(titulo_g), align="C", new_x="LMARGIN", new_y="NEXT")
                    pdf.set_font(fonte, "", 8.8)
                    pdf.set_text_color(71, 85, 105)
                    pdf.multi_cell(pdf.epw, 4.5, txt(legenda_g), align="C", new_x="LMARGIN", new_y="NEXT")
                    pdf.set_text_color(15, 23, 42)
                    pdf.ln(4)

            # 4. Detalhes Técnicos (seção final com fórmulas e teoremas)
            pdf.add_page()
            secao_titulo("4. Detalhes Técnicos")
            pdf.set_font(fonte, "B", 9.5)
            pdf.cell(0, 6, txt("Fórmulas e modelo matemático:"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font(fonte, "", 9)
            formulas_txt = (
                f"• Velocidade média: v_méd = Δs / Δt = {_fmt_num_compacto(res.distancia_total_km)} / "
                f"({_fmt_num(res.tempo_total_min, 2)} / 60) = {_fmt_num(res.velocidade_media_kmh, 2)} km/h\n"
                "• Velocidade instantânea: v(t) = 60 · s'(t) (em km/h), onde s(t) é modelada por spline cúbica C² estritamente crescente.\n"
                "• Aceleração instantânea: a(t) = v'(t) (em km/h por min).\n"
                "• Distância em excesso: obtida pela integral numérica ∫ v(t)/60 dt nos intervalos em que v(t) > limite."
            )
            pdf.multi_cell(pdf.epw, 4.8, txt(formulas_txt), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2.5)

            pdf.set_font(fonte, "B", 9.5)
            pdf.cell(0, 6, txt("Teorema do Valor Médio (TVM) e Pontos Críticos:"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font(fonte, "", 9)
            pdf.multi_cell(pdf.epw, 4.8, txt(_formatar_texto_pt_br(res.explicacao_calculo)), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

            if eh_constante:
                pdf.set_font(fonte, "B", 9)
                pdf.cell(0, 5.5, txt("Pontos onde v(c) = v_méd:"), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font(fonte, "", 8.8)
                pdf.multi_cell(
                    pdf.epw,
                    4.5,
                    txt(
                        f"  Todos os instantes c ∈ (0, {_fmt_num(res.tempo_total_min, 2)} min) satisfazem "
                        f"v(c) = {_fmt_num(res.velocidade_media_kmh, 2)} km/h (ex.: c = {_fmt_num(res.tempo_total_min / 2.0, 4)} min)."
                    ),
                    new_x="LMARGIN",
                    new_y="NEXT",
                )
                pdf.ln(1.5)
            elif res.pontos_tvm:
                pdf.set_font(fonte, "B", 9)
                pdf.cell(0, 5.5, txt("Pontos onde v(c) = v_méd:"), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font(fonte, "", 8.8)
                for idx, p in enumerate(res.pontos_tvm, start=1):
                    pdf.multi_cell(
                        pdf.epw,
                        4.5,
                        txt(
                            f"  {idx}. c = {_fmt_num(p.tempo_min, 4)} min ({formatar_minutos_para_mmss(p.tempo_min)}) "
                            f"| s(c) = {_fmt_num(p.posicao_km, 4)} km | v(c) = {_fmt_num(p.velocidade_kmh, 2)} km/h"
                        ),
                        new_x="LMARGIN",
                        new_y="NEXT",
                    )
                pdf.ln(1.5)

            pdf.set_font(fonte, "B", 9)
            pdf.cell(0, 5.5, txt("Pontos críticos da velocidade (v'(t) = 0):"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font(fonte, "", 8.8)
            if eh_constante:
                pdf.multi_cell(
                    pdf.epw,
                    4.5,
                    txt("  No perfil constante, v'(t) = a(t) = 0 em todo o intervalo [0, T]."),
                    new_x="LMARGIN",
                    new_y="NEXT",
                )
            elif res.pontos_criticos:
                for idx, pc in enumerate(res.pontos_criticos, start=1):
                    pdf.multi_cell(
                        pdf.epw,
                        4.5,
                        txt(
                            f"  {idx}. t = {_fmt_num(pc.tempo_min, 3)} min | km {_fmt_num(pc.posicao_km, 3)} | "
                            f"v(t) = {_fmt_num(pc.velocidade_kmh, 2)} km/h | v''(t) = {_fmt_num(pc.derivada_segunda, 2)} -> {pc.classificacao}"
                        ),
                        new_x="LMARGIN",
                        new_y="NEXT",
                    )
            else:
                pdf.cell(0, 5, txt("  Nenhum ponto crítico interior encontrado."), new_x="LMARGIN", new_y="NEXT")

            pdf.ln(3)
            pdf.set_font(fonte, "I", 8.5)
            pdf.set_text_color(100, 116, 139)
            pdf.multi_cell(
                pdf.epw,
                4.5,
                txt(
                    "Observação: Apenas v_méd > v_limite comprova infração pelo TVM a partir dos dois pórticos. "
                    "O perfil oscilatório é modelado de forma determinística a partir da placa apenas para fins didáticos."
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.output(caminho_pdf)
        finally:
            for _chave, caminho_img in imagens:
                if os.path.exists(caminho_img):
                    os.remove(caminho_img)
