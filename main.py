"""
Ponto de entrada do Sistema Desktop de Fiscalização por Trecho (13 km).

Execute diretamente no Windows ou Linux com:
    python main.py
"""

from __future__ import annotations

import tkinter as tk

from interface import AplicacaoRadarCalculo


def main() -> None:
    """Inicializa a janela principal Tkinter e inicia o loop de eventos."""
    root = tk.Tk()
    AplicacaoRadarCalculo(root)
    root.mainloop()


if __name__ == "__main__":
    main()
