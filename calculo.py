"""
Módulo matemático do Sistema de Fiscalização por Trecho (13 km).

Aplica conceitos de Cálculo Diferencial e Integral (Cálculo 1) para modelar
a trajetória de um veículo e verificar infrações de velocidade:
- Modelagem da posição s(t) via interpolação por spline cúbica C² monotônica;
- Derivada primeira s'(t) para velocidade instantânea v(t);
- Derivada segunda s''(t) para aceleração a(t) e teste da derivada segunda;
- Teorema do Valor Médio (Lagrange) para detecção garantida pela média;
- Pontos críticos (v'(t) = 0) para localizar máximos locais e globais;
- Método numérico de Brent (brentq) para raízes de v(t) = limite e v(t) = v_med;
- Integração numérica (quad) para calcular a distância percorrida em excesso.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq


NOME_PROGRAMA: str = "Fiscalização de Velocidade por Trecho"
TITULO_PROGRAMA: str = "Fiscalização de Velocidade por Trecho"

DISTANCIA_PERCURSO_KM: float = 13.0
LIMITE_PADRAO_KMH: float = 80.0
TEMPO_MIN_MINUTOS: float = 1.5
TEMPO_MAX_MINUTOS: float = 300.0
LIMITE_MIN_KMH: float = 10.0
LIMITE_MAX_KMH: float = 200.0

MODO_PERFIL_OSCILATORIO: str = "oscilatorio"
MODO_PERFIL_CONSTANTE: str = "constante"
MODOS_PERFIL_VALIDOS: tuple[str, ...] = (
    MODO_PERFIL_OSCILATORIO,
    MODO_PERFIL_CONSTANTE,
)

_REGEX_PLACA_ANTIGA = re.compile(r"^[A-Z]{3}-[0-9]{4}$")
_REGEX_PLACA_MERCOSUL = re.compile(r"^[A-Z]{3}[0-9][A-Z][0-9]{2}$")
_REGEX_HORARIO_24H = re.compile(r"^([0-9]{2}):([0-9]{2}):([0-9]{2})$")


@dataclass(frozen=True)
class PontoTVM:
    """Representa um instante c em (0, T) que satisfaz o Teorema do Valor Médio."""

    tempo_min: float
    posicao_km: float
    velocidade_kmh: float


@dataclass(frozen=True)
class PontoCritico:
    """Representa um ponto crítico interior onde v'(t) = a(t) = 0."""

    tempo_min: float
    posicao_km: float
    velocidade_kmh: float
    derivada_segunda: float
    classificacao: str  # "Máximo local", "Mínimo local" ou "Inflexão"


@dataclass(frozen=True)
class TrechoExcesso:
    """Intervalo contínuo [t_inicio, t_fim] no qual v(t) > limite."""

    tempo_inicio_min: float
    tempo_fim_min: float
    pos_inicio_km: float
    pos_fim_km: float
    duracao_min: float
    distancia_km: float
    velocidade_max_kmh: float


@dataclass
class ResultadoAnalise:
    """Estrutura completa com os resultados matemáticos e funções avaliáveis."""

    placa: str
    formato_placa: str
    distancia_total_km: float
    tempo_total_min: float
    limite_kmh: float
    velocidade_media_kmh: float
    velocidade_max_kmh: float
    tempo_vmax_min: float
    pos_vmax_km: float
    velocidade_min_kmh: float
    infracao: bool
    garantido_por_tvm: bool
    pontos_tvm: list[PontoTVM]
    pontos_criticos: list[PontoCritico]
    cruzamentos_limite_min: list[float]
    trechos_excesso: list[TrechoExcesso]
    tempo_excesso_min: float
    distancia_excesso_km: float
    percentual_excesso: float
    explicacao_calculo: str
    expressoes_simbolicas: list[dict[str, str]]
    # Funções vetorizadas/escalares para plotagem e inspeção
    s_func: Callable[[np.ndarray | float], np.ndarray | float] = field(repr=False)
    v_func: Callable[[np.ndarray | float], np.ndarray | float] = field(repr=False)
    a_func: Callable[[np.ndarray | float], np.ndarray | float] = field(repr=False)
    modo_perfil: str = MODO_PERFIL_OSCILATORIO
    horario_entrada: str | None = None
    horario_saida: str | None = None


def validar_placa(placa_bruta: str) -> tuple[str, str]:
    """
    Valida a placa do veículo nos padrões brasileiro antigo (AAA-0000) e Mercosul (AAA0A00).

    Conceito aplicado: normalização e validação sintática de entradas antes da
    geração determinística do modelo funcional s(t).
    """
    if not isinstance(placa_bruta, str):
        raise ValueError("A placa deve ser um texto válido.")

    placa = placa_bruta.strip().upper()
    if not placa:
        raise ValueError("Informe a placa do veículo (ex.: ABC-1234 ou ABC1D23).")

    if _REGEX_PLACA_ANTIGA.match(placa):
        return placa, "Antigo (AAA-0000)"
    if _REGEX_PLACA_MERCOSUL.match(placa):
        return placa, "Mercosul (AAA0A00)"

    raise ValueError(
        f"Placa inválida: '{placa}'. Use o formato antigo AAA-0000 (ex.: ABC-1234) "
        "ou o padrão Mercosul AAA0A00 (ex.: ABC1D23)."
    )


def validar_horario_24h(horario_bruto: str, nome_campo: str = "horário") -> tuple[str, int]:
    """
    Valida um horário no formato hh:mm:ss (24 horas) e retorna (texto_normalizado, total_segundos).
    """
    if not isinstance(horario_bruto, str):
        raise ValueError(f"O {nome_campo} deve ser um texto válido no formato hh:mm:ss.")

    texto = horario_bruto.strip()
    if not texto:
        raise ValueError(f"Informe o {nome_campo} no formato hh:mm:ss (ex.: 14:30:00).")

    correspondencia = _REGEX_HORARIO_24H.match(texto)
    if not correspondencia:
        raise ValueError(
            f"Formato inválido para o {nome_campo}: '{texto}'. "
            "Use o formato hh:mm:ss (ex.: 14:30:00)."
        )

    horas = int(correspondencia.group(1))
    minutos = int(correspondencia.group(2))
    segundos = int(correspondencia.group(3))

    if not (0 <= horas <= 23):
        raise ValueError(
            f"Hora inválida no {nome_campo} ('{texto}'): as horas devem estar entre 00 e 23."
        )
    if not (0 <= minutos <= 59):
        raise ValueError(
            f"Minutos inválidos no {nome_campo} ('{texto}'): os minutos devem estar entre 00 e 59."
        )
    if not (0 <= segundos <= 59):
        raise ValueError(
            f"Segundos inválidos no {nome_campo} ('{texto}'): os segundos devem estar entre 00 e 59."
        )

    total_segundos = horas * 3600 + minutos * 60 + segundos
    return f"{horas:02d}:{minutos:02d}:{segundos:02d}", total_segundos


def calcular_tempo_travessia(
    horario_entrada_bruto: str,
    horario_saida_bruto: str,
) -> tuple[str, str, float]:
    """
    Calcula o tempo de travessia em minutos a partir dos horários de entrada e saída (hh:mm:ss).

    Se o horário de saída for menor que o de entrada, considera passagem pela meia-noite.
    Valida igualdade entre entrada e saída e os limites mínimo e máximo de travessia.
    """
    entrada_norm, seg_entrada = validar_horario_24h(horario_entrada_bruto, "horário de entrada")
    saida_norm, seg_saida = validar_horario_24h(horario_saida_bruto, "horário de saída")

    if seg_entrada == seg_saida:
        raise ValueError(
            f"O horário de entrada ({entrada_norm}) e o horário de saída ({saida_norm}) "
            "não podem ser iguais."
        )

    if seg_saida < seg_entrada:
        diff_segundos = (86400 - seg_entrada) + seg_saida
    else:
        diff_segundos = seg_saida - seg_entrada

    minutos = diff_segundos / 60.0

    if minutos < TEMPO_MIN_MINUTOS or minutos > TEMPO_MAX_MINUTOS:
        v_implicita = DISTANCIA_PERCURSO_KM / (minutos / 60.0)
        raise ValueError(
            f"Tempo de travessia fora da faixa permitida ({TEMPO_MIN_MINUTOS:.1f} a {TEMPO_MAX_MINUTOS:.0f} min). "
            f"Entrada: {entrada_norm} | Saída: {saida_norm} | "
            f"Tempo calculado: {minutos:.2f} min (velocidade média implícita de {v_implicita:.1f} km/h)."
        )

    return entrada_norm, saida_norm, float(minutos)


def converter_tempo_para_minutos(tempo_bruto: str | float | int) -> float:
    """
    Converte o tempo de travessia digitado em minutos decimais ou no formato mm:ss.

    Garante valor estritamente positivo e dentro de limites físicos realistas
    para o percurso de 13 km, prevenindo divisões por zero em v_med = 13 / (T/60).
    """
    if isinstance(tempo_bruto, (int, float)):
        minutos = float(tempo_bruto)
    elif isinstance(tempo_bruto, str):
        texto = tempo_bruto.strip()
        if not texto:
            raise ValueError("Informe o tempo de travessia (em minutos ou no formato mm:ss).")

        if ":" in texto:
            partes = texto.split(":")
            if len(partes) != 2:
                raise ValueError(
                    f"Formato de tempo inválido: '{texto}'. Use mm:ss (ex.: 10:30) ou minutos (ex.: 10.5)."
                )
            min_str, seg_str = partes[0].strip(), partes[1].strip()
            if not (min_str.isdigit() and seg_str.isdigit()):
                raise ValueError(
                    f"Tempo inválido: '{texto}'. Minutos e segundos devem ser números inteiros não negativos."
                )
            mm = int(min_str)
            ss = int(seg_str)
            if ss >= 60:
                raise ValueError(
                    f"Segundos inválidos em '{texto}': devem estar entre 00 e 59."
                )
            minutos = mm + ss / 60.0
        else:
            texto_num = texto.replace(",", ".")
            try:
                minutos = float(texto_num)
            except ValueError as exc:
                raise ValueError(
                    f"Tempo inválido: '{texto}'. Digite minutos (ex.: 12.5) ou mm:ss (ex.: 12:30)."
                ) from exc
    else:
        raise ValueError("Tipo de dado inválido para o tempo de travessia.")

    if not np.isfinite(minutos) or minutos <= 0.0:
        raise ValueError("O tempo de travessia deve ser estritamente maior que zero.")

    if minutos < TEMPO_MIN_MINUTOS or minutos > TEMPO_MAX_MINUTOS:
        v_implicita = DISTANCIA_PERCURSO_KM / (minutos / 60.0)
        raise ValueError(
            f"Tempo fora da faixa realista ({TEMPO_MIN_MINUTOS:.1f} a {TEMPO_MAX_MINUTOS:.0f} min). "
            f"O valor informado ({minutos:.2f} min) implicaria velocidade média de {v_implicita:.1f} km/h."
        )

    return float(minutos)


def validar_limite_velocidade(limite_bruto: str | float | int) -> float:
    """
    Valida a velocidade máxima permitida da via em km/h.

    Previne valores negativos, nulos ou irreais para a via monitorada.
    """
    if isinstance(limite_bruto, (int, float)):
        limite = float(limite_bruto)
    elif isinstance(limite_bruto, str):
        texto = limite_bruto.strip().replace(",", ".")
        if not texto:
            raise ValueError("Informe o limite de velocidade da via em km/h.")
        try:
            limite = float(texto)
        except ValueError as exc:
            raise ValueError(
                f"Limite de velocidade inválido: '{limite_bruto}'. Informe um número positivo em km/h."
            ) from exc
    else:
        raise ValueError("Tipo de dado inválido para o limite de velocidade.")

    if not np.isfinite(limite) or limite <= 0.0:
        raise ValueError("O limite de velocidade deve ser maior que zero.")

    if limite < LIMITE_MIN_KMH or limite > LIMITE_MAX_KMH:
        raise ValueError(
            f"Limite de velocidade fora da faixa realista ({LIMITE_MIN_KMH:.0f} a {LIMITE_MAX_KMH:.0f} km/h)."
        )

    return float(limite)


def formatar_minutos_para_mmss(minutos: float) -> str:
    """Converte um valor em minutos decimais para representação legível mm:ss."""
    total_segundos = max(0, int(round(minutos * 60.0)))
    mm, ss = divmod(total_segundos, 60)
    return f"{mm:02d}:{ss:02d}"


def gerar_semente_placa(placa: str) -> int:
    """
    Gera uma semente inteira determinística a partir do hash SHA-256 da placa.

    Garante que a mesma placa e o mesmo tempo de travessia produzam sempre o
    mesmo perfil de movimento s(t), independentemente do ambiente de execução.
    """
    digest = hashlib.sha256(placa.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _minimo_derivada_spline(spline: CubicSpline) -> float:
    """
    Calcula o mínimo global exato de s'(t) em [t_0, t_N] para uma spline cúbica.

    Em cada trecho [t_k, t_{k+1}], s_k(t) é cúbica, logo s_k'(t) é quadrática.
    O mínimo ocorre nas extremidades do subintervalo ou no vértice da parábola
    onde s_k''(t) = 0.
    """
    c = spline.c  # shape (4, n_trechos): c[0]*dt^3 + c[1]*dt^2 + c[2]*dt + c[3]
    x = spline.x
    min_val = float("inf")

    for k in range(len(x) - 1):
        h = float(x[k + 1] - x[k])
        c3, c2, c1 = float(c[0, k]), float(c[1, k]), float(c[2, k])

        # Extremos do trecho: dt = 0 e dt = h
        candidatos = [0.0, h]
        if abs(c3) > 1e-14:
            dt_vertice = -c2 / (3.0 * c3)
            if 0.0 < dt_vertice < h:
                candidatos.append(dt_vertice)

        for dt in candidatos:
            deriv = 3.0 * c3 * dt * dt + 2.0 * c2 * dt + c1
            if deriv < min_val:
                min_val = deriv

    return min_val


def _gerar_expressoes_simbolicas(spline: CubicSpline) -> list[dict[str, str]]:
    """
    Constrói e deriva simbolicamente com SymPy as expressões de s(t), v(t) e a(t)
    para cada subintervalo [t_k, t_{k+1}] da spline cúbica.

    Conceito aplicado: derivação simbólica da posição s(t) para obter a taxa de
    variação instantânea v(t) = 60*s'(t) (km/h) e a aceleração a(t) = v'(t) (km/h/min).
    """
    t_sym = sp.Symbol("t", real=True)
    expressoes: list[dict[str, str]] = []
    c = spline.c
    x = spline.x

    for k in range(len(x) - 1):
        t_k = float(x[k])
        t_k1 = float(x[k + 1])
        dt = t_sym - sp.Float(round(t_k, 4))
        s_expr = (
            sp.Float(round(float(c[0, k]), 6)) * dt**3
            + sp.Float(round(float(c[1, k]), 6)) * dt**2
            + sp.Float(round(float(c[2, k]), 6)) * dt
            + sp.Float(round(float(c[3, k]), 6))
        )
        v_expr = sp.simplify(60 * sp.diff(s_expr, t_sym))
        a_expr = sp.simplify(sp.diff(v_expr, t_sym))
        expressoes.append(
            {
                "intervalo": f"[{t_k:.2f}, {t_k1:.2f}] min",
                "s_t": str(s_expr),
                "v_t": str(v_expr),
                "a_t": str(a_expr),
            }
        )

    return expressoes


def validar_modo_perfil(modo_perfil: str) -> str:
    """Valida o modo de trajetória ('oscilatorio' ou 'constante')."""
    if not isinstance(modo_perfil, str):
        raise ValueError("O modo de perfil deve ser um texto válido ('oscilatorio' ou 'constante').")
    modo = modo_perfil.strip().lower()
    if modo not in MODOS_PERFIL_VALIDOS:
        raise ValueError(
            f"Modo de perfil inválido: '{modo_perfil}'. "
            f"Use um dos valores: {', '.join(MODOS_PERFIL_VALIDOS)}."
        )
    return modo


def construir_perfil_constante(
    tempo_total_min: float, distancia_km: float = DISTANCIA_PERCURSO_KM
) -> tuple[CubicSpline, list[dict[str, str]]]:
    """
    Constrói o perfil de velocidade constante v(t) = v_méd (mínimo garantido pelo TVM).

    Satisfaz s(0) = 0, s(T) = distancia_km, s'(t) = distancia_km / T e a(t) = 0.
    """
    t_nos = np.array([0.0, tempo_total_min], dtype=float)
    s_nos = np.array([0.0, distancia_km], dtype=float)
    spline = CubicSpline(t_nos, s_nos, bc_type="natural")
    expressoes = _gerar_expressoes_simbolicas(spline)
    return spline, expressoes


def construir_perfil_posicao(
    placa: str, tempo_total_min: float, distancia_km: float = DISTANCIA_PERCURSO_KM
) -> tuple[CubicSpline, list[dict[str, str]]]:
    """
    Constrói a função posição s(t) contínua, derivável (classe C²) e estritamente
    crescente (s'(t) > 0), satisfazendo s(0) = 0 e s(T) = 13 km.

    Conceitos aplicados:
    - Funções reais contínuas e deriváveis em [0, T];
    - Interpolação por spline cúbica natural a partir de pontos de controle
      determinísticos derivados do hash SHA-256 da placa;
    - Garantia de monotonicidade (s'(t) > 0, o veículo nunca recua).
    """
    semente = gerar_semente_placa(placa)
    rng = np.random.default_rng(semente)

    tau = np.array([0.0, 0.12, 0.26, 0.42, 0.58, 0.74, 0.88, 1.0], dtype=float)
    dt_norm = np.diff(tau)

    # Gera velocidades médias relativas por trecho, incluindo variação realista
    # (arrancada, aceleração/ultrapassagem e desaceleração).
    pesos = rng.uniform(0.45, 1.75, size=len(dt_norm))
    # Amplifica levemente um trecho aleatório para simular ultrapassagem/pico realista
    idx_pico = int(rng.integers(1, len(pesos) - 1))
    pesos[idx_pico] *= float(rng.uniform(1.15, 1.45))

    deslocamentos = pesos * dt_norm
    s_acum = np.concatenate([[0.0], np.cumsum(deslocamentos)])
    s_nos = (s_acum / s_acum[-1]) * distancia_km
    s_nos[0] = 0.0
    s_nos[-1] = distancia_km

    t_nos = tau * tempo_total_min
    s_linear = tau * distancia_km

    # Mistura convexa apenas se algum trecho causar s'(t) <= 0 (overshoot da spline)
    min_derivada_exigida = 0.10 * (distancia_km / tempo_total_min)
    spline = CubicSpline(t_nos, s_nos, bc_type="natural")

    alpha = 0.0
    while _minimo_derivada_spline(spline) < min_derivada_exigida and alpha < 1.0:
        alpha = min(1.0, alpha + 0.05)
        s_ajustado = (1.0 - alpha) * s_nos + alpha * s_linear
        s_ajustado[0] = 0.0
        s_ajustado[-1] = distancia_km
        spline = CubicSpline(t_nos, s_ajustado, bc_type="natural")

    expressoes = _gerar_expressoes_simbolicas(spline)
    return spline, expressoes


def _encontrar_raizes_brentq(
    func: Callable[[float], float],
    t_inicio: float,
    t_fim: float,
    pontos_extras: list[float] | None = None,
    n_grade: int = 1200,
    tol: float = 1e-9,
) -> list[float]:
    """
    Localiza todas as raízes de func(t) = 0 no intervalo [t_inicio, t_fim]
    combinando varredura em grade fina, pontos críticos e o método numérico
    de Brent (scipy.optimize.brentq).
    """
    grade = np.linspace(t_inicio, t_fim, n_grade)
    if pontos_extras:
        extras_validos = [p for p in pontos_extras if t_inicio < p < t_fim]
        if extras_validos:
            grade = np.unique(np.sort(np.concatenate([grade, extras_validos])))

    valores = np.array([float(func(float(t))) for t in grade])
    raizes: list[float] = []

    for i, val in enumerate(valores):
        if abs(val) < 1e-10:
            raizes.append(float(grade[i]))

    for i in range(len(grade) - 1):
        fa, fb = valores[i], valores[i + 1]
        if fa * fb < 0.0:
            raiz = float(brentq(func, float(grade[i]), float(grade[i + 1]), xtol=tol))
            raizes.append(raiz)

    # Remove duplicatas muito próximas
    raizes_unicas: list[float] = []
    for r in sorted(raizes):
        if not raizes_unicas or abs(r - raizes_unicas[-1]) > 1e-5:
            raizes_unicas.append(r)

    return raizes_unicas


def _encontrar_pontos_criticos(
    spline: CubicSpline,
    ds: CubicSpline,
    d2s: CubicSpline,
) -> list[PontoCritico]:
    """
    Encontra os pontos críticos interiores de v(t) onde v'(t) = a(t) = 0
    e aplica o Teste da Derivada Segunda (v''(t)) para classificá-los.

    Conceitos aplicados:
    - Pontos críticos (Teorema de Fermat / Teorema de Rolle entre zeros de v');
    - Teste da Derivada Segunda: v''(t) < 0 indica máximo local; v''(t) > 0, mínimo local.
    """
    c = spline.c
    x = spline.x
    pontos: list[PontoCritico] = []
    t_total = float(x[-1])

    for k in range(len(x) - 1):
        h = float(x[k + 1] - x[k])
        c3, c2 = float(c[0, k]), float(c[1, k])
        # v_k'(t) = 60 * (6*c3*dt + 2*c2) = 0  =>  dt = -c2 / (3*c3)
        if abs(c3) > 1e-14:
            dt = -c2 / (3.0 * c3)
            if 1e-9 < dt < h - 1e-9:
                t_crit = float(x[k] + dt)
                if 1e-7 < t_crit < t_total - 1e-7:
                    v_segunda = 360.0 * c3  # d²v/dt² em km/h/min²
                    if v_segunda < -1e-9:
                        classe = "Máximo local"
                    elif v_segunda > 1e-9:
                        classe = "Mínimo local"
                    else:
                        classe = "Ponto de inflexão"
                    pontos.append(
                        PontoCritico(
                            tempo_min=t_crit,
                            posicao_km=float(spline(t_crit)),
                            velocidade_kmh=float(60.0 * ds(t_crit)),
                            derivada_segunda=float(v_segunda),
                            classificacao=classe,
                        )
                    )

    # Ordena por instante e remove possíveis duplicatas numéricas
    pontos.sort(key=lambda p: p.tempo_min)
    return pontos


def _maximo_no_intervalo(
    v_escalar: Callable[[float], float],
    t_a: float,
    t_b: float,
    pontos_criticos: list[PontoCritico],
) -> tuple[float, float]:
    """Determina o valor máximo de v(t) e o instante em que ocorre dentro de [t_a, t_b]."""
    candidatos = [t_a, t_b] + [p.tempo_min for p in pontos_criticos if t_a < p.tempo_min < t_b]
    melhor_t = candidatos[0]
    melhor_v = v_escalar(melhor_t)
    for tc in candidatos[1:]:
        vc = v_escalar(tc)
        if vc > melhor_v:
            melhor_v = vc
            melhor_t = tc
    return melhor_t, melhor_v


def analisar_percurso_por_horarios(
    placa_bruta: str,
    horario_entrada_bruto: str,
    horario_saida_bruto: str,
    limite_bruto: str | float | int = LIMITE_PADRAO_KMH,
    modo_perfil: str = MODO_PERFIL_OSCILATORIO,
) -> ResultadoAnalise:
    """
    Executa a análise completa a partir da placa, horário de entrada e horário de saída (hh:mm:ss).
    """
    entrada_norm, saida_norm, tempo_total_min = calcular_tempo_travessia(
        horario_entrada_bruto, horario_saida_bruto
    )
    resultado = analisar_percurso(
        placa_bruta, tempo_total_min, limite_bruto, modo_perfil=modo_perfil
    )
    resultado.horario_entrada = entrada_norm
    resultado.horario_saida = saida_norm
    return resultado


def analisar_percurso(
    placa_bruta: str,
    tempo_bruto: str | float | int,
    limite_bruto: str | float | int = LIMITE_PADRAO_KMH,
    modo_perfil: str = MODO_PERFIL_OSCILATORIO,
) -> ResultadoAnalise:
    """
    Executa a análise completa de Cálculo 1 para o percurso de 13 km.

    Passos matemáticos:
    1. Validação das entradas e cálculo de v_med = 13 / (T / 60).
    2. Construção do perfil s(t) em [0, T]: constante (mínimo pelo TVM) ou
       oscilatório determinístico (simulação didática).
    3. Derivação analítica: v(t) = 60*s'(t) e a(t) = v'(t).
    4. Aplicação do Teorema do Valor Médio (TVM) para localizar c tal que v(c) = v_med
       e determinar infração comprovada exclusivamente quando v_med > v_limite.
    5. Busca de pontos críticos (v'(t) = 0) e Teste da Derivada Segunda para extremos globais.
    6. Localização de raízes de v(t) = limite via brentq e análise de sinal.
    7. Integração numérica (scipy.integrate.quad) nos trechos acima do limite.
    """
    placa, formato_placa = validar_placa(placa_bruta)
    tempo_total_min = converter_tempo_para_minutos(tempo_bruto)
    limite_kmh = validar_limite_velocidade(limite_bruto)
    modo_perfil = validar_modo_perfil(modo_perfil)

    distancia_km = DISTANCIA_PERCURSO_KM
    velocidade_media_kmh = distancia_km / (tempo_total_min / 60.0)
    garantido_por_tvm = velocidade_media_kmh > limite_kmh
    infracao = garantido_por_tvm

    if modo_perfil == MODO_PERFIL_CONSTANTE:
        spline, expressoes_simbolicas = construir_perfil_constante(tempo_total_min, distancia_km)
    else:
        spline, expressoes_simbolicas = construir_perfil_posicao(placa, tempo_total_min, distancia_km)

    ds = spline.derivative(1)
    d2s = spline.derivative(2)

    def s_func(t: np.ndarray | float) -> np.ndarray | float:
        return spline(t)

    def v_func(t: np.ndarray | float) -> np.ndarray | float:
        return 60.0 * ds(t)

    def a_func(t: np.ndarray | float) -> np.ndarray | float:
        if modo_perfil == MODO_PERFIL_CONSTANTE:
            arr = np.asarray(t, dtype=float)
            if arr.ndim == 0:
                return 0.0
            return np.zeros_like(arr, dtype=float)
        return 60.0 * d2s(t)

    def v_escalar(t: float) -> float:
        return float(60.0 * ds(t))

    if modo_perfil == MODO_PERFIL_CONSTANTE:
        pontos_criticos: list[PontoCritico] = []
        tempo_vmax_min = 0.5 * tempo_total_min
        velocidade_max_kmh = velocidade_media_kmh
        velocidade_min_kmh = velocidade_media_kmh
        pos_vmax_km = 0.5 * distancia_km
        pontos_tvm = [
            PontoTVM(
                tempo_min=0.5 * tempo_total_min,
                posicao_km=0.5 * distancia_km,
                velocidade_kmh=velocidade_media_kmh,
            )
        ]
        cruzamentos_interiores: list[float] = []
        if garantido_por_tvm:
            trechos_excesso = [
                TrechoExcesso(
                    tempo_inicio_min=0.0,
                    tempo_fim_min=tempo_total_min,
                    pos_inicio_km=0.0,
                    pos_fim_km=distancia_km,
                    duracao_min=tempo_total_min,
                    distancia_km=distancia_km,
                    velocidade_max_kmh=velocidade_media_kmh,
                )
            ]
            tempo_excesso_min = float(tempo_total_min)
            distancia_excesso_km = float(distancia_km)
            percentual_excesso = 100.0
        else:
            trechos_excesso = []
            tempo_excesso_min = 0.0
            distancia_excesso_km = 0.0
            percentual_excesso = 0.0
    else:
        # 1. Pontos críticos e extremos globais
        pontos_criticos = _encontrar_pontos_criticos(spline, ds, d2s)
        t_criticos = [p.tempo_min for p in pontos_criticos]

        candidatos_extremos = [0.0, tempo_total_min] + t_criticos
        valores_extremos = [(t_c, v_escalar(t_c)) for t_c in candidatos_extremos]
        tempo_vmax_min, velocidade_max_kmh = max(valores_extremos, key=lambda item: item[1])
        _, velocidade_min_kmh = min(valores_extremos, key=lambda item: item[1])
        pos_vmax_km = float(spline(tempo_vmax_min))

        # 2. Teorema do Valor Médio: encontrar c em (0, T) onde v(c) = v_med
        raizes_tvm = _encontrar_raizes_brentq(
            lambda t: v_escalar(t) - velocidade_media_kmh,
            0.0,
            tempo_total_min,
            pontos_extras=t_criticos,
        )
        pontos_tvm = [
            PontoTVM(
                tempo_min=c_val,
                posicao_km=float(spline(c_val)),
                velocidade_kmh=v_escalar(c_val),
            )
            for c_val in raizes_tvm
            if 1e-6 < c_val < tempo_total_min - 1e-6
        ]
        # Caso raro de função estritamente linear ou c muito próximo da borda
        if not pontos_tvm and raizes_tvm:
            c_val = raizes_tvm[0]
            pontos_tvm = [
                PontoTVM(
                    tempo_min=c_val,
                    posicao_km=float(spline(c_val)),
                    velocidade_kmh=v_escalar(c_val),
                )
            ]

        # 3. Cruzamentos com o limite de velocidade e análise de sinal
        raizes_limite = _encontrar_raizes_brentq(
            lambda t: v_escalar(t) - limite_kmh,
            0.0,
            tempo_total_min,
            pontos_extras=t_criticos,
        )

        fronteiras = [0.0]
        for r in raizes_limite:
            if 1e-6 < r < tempo_total_min - 1e-6:
                fronteiras.append(r)
        fronteiras.append(tempo_total_min)

        intervalos_brutos: list[tuple[float, float]] = []
        for i in range(len(fronteiras) - 1):
            t_a, t_b = fronteiras[i], fronteiras[i + 1]
            if t_b - t_a < 1e-7:
                continue
            t_medio = 0.5 * (t_a + t_b)
            if v_escalar(t_medio) > limite_kmh:
                if intervalos_brutos and abs(intervalos_brutos[-1][1] - t_a) < 1e-5:
                    intervalos_brutos[-1] = (intervalos_brutos[-1][0], t_b)
                else:
                    intervalos_brutos.append((t_a, t_b))

        trechos_excesso = []
        for t_ini, t_fim in intervalos_brutos:
            pos_ini = float(spline(t_ini))
            pos_fim = float(spline(t_fim))
            # Integração numérica da velocidade em km/min no intervalo em excesso
            dist_trecho, _ = quad(lambda t: float(ds(t)), t_ini, t_fim, epsabs=1e-9, epsrel=1e-9)
            _, vmax_trecho = _maximo_no_intervalo(v_escalar, t_ini, t_fim, pontos_criticos)
            trechos_excesso.append(
                TrechoExcesso(
                    tempo_inicio_min=t_ini,
                    tempo_fim_min=t_fim,
                    pos_inicio_km=pos_ini,
                    pos_fim_km=pos_fim,
                    duracao_min=t_fim - t_ini,
                    distancia_km=float(dist_trecho),
                    velocidade_max_kmh=float(vmax_trecho),
                )
            )

        tempo_excesso_min = float(sum(tr.duracao_min for tr in trechos_excesso))
        distancia_excesso_km = float(sum(tr.distancia_km for tr in trechos_excesso))
        percentual_excesso = (distancia_excesso_km / distancia_km) * 100.0
        cruzamentos_interiores = [r for r in raizes_limite if 1e-6 < r < tempo_total_min - 1e-6]

    explicacao = _montar_explicacao_calculo(
        tempo_total_min=tempo_total_min,
        distancia_km=distancia_km,
        velocidade_media_kmh=velocidade_media_kmh,
        velocidade_max_kmh=velocidade_max_kmh,
        tempo_vmax_min=tempo_vmax_min,
        pos_vmax_km=pos_vmax_km,
        limite_kmh=limite_kmh,
        pontos_tvm=pontos_tvm,
        garantido_por_tvm=garantido_por_tvm,
        infracao=infracao,
        trechos_excesso=trechos_excesso,
        modo_perfil=modo_perfil,
    )

    return ResultadoAnalise(
        placa=placa,
        formato_placa=formato_placa,
        distancia_total_km=distancia_km,
        tempo_total_min=tempo_total_min,
        limite_kmh=limite_kmh,
        velocidade_media_kmh=velocidade_media_kmh,
        velocidade_max_kmh=velocidade_max_kmh,
        tempo_vmax_min=tempo_vmax_min,
        pos_vmax_km=pos_vmax_km,
        velocidade_min_kmh=velocidade_min_kmh,
        infracao=infracao,
        garantido_por_tvm=garantido_por_tvm,
        pontos_tvm=pontos_tvm,
        pontos_criticos=pontos_criticos,
        cruzamentos_limite_min=cruzamentos_interiores,
        trechos_excesso=trechos_excesso,
        tempo_excesso_min=tempo_excesso_min,
        distancia_excesso_km=distancia_excesso_km,
        percentual_excesso=percentual_excesso,
        explicacao_calculo=explicacao,
        expressoes_simbolicas=expressoes_simbolicas,
        s_func=s_func,
        v_func=v_func,
        a_func=a_func,
        modo_perfil=modo_perfil,
    )


def _montar_explicacao_calculo(
    *,
    tempo_total_min: float,
    distancia_km: float,
    velocidade_media_kmh: float,
    velocidade_max_kmh: float,
    tempo_vmax_min: float,
    pos_vmax_km: float,
    limite_kmh: float,
    pontos_tvm: list[PontoTVM],
    garantido_por_tvm: bool,
    infracao: bool,
    trechos_excesso: list[TrechoExcesso],
    modo_perfil: str = MODO_PERFIL_OSCILATORIO,
) -> str:
    """Redige a justificativa matemática passo a passo baseada no TVM e nos teoremas de Cálculo 1."""
    if modo_perfil == MODO_PERFIL_CONSTANTE:
        info_c = "todo instante c ∈ (0, T) (ex.: c = " + f"{tempo_total_min / 2.0:.2f} min)"
    else:
        lista_c = ", ".join(
            f"c = {p.tempo_min:.2f} min (km {p.posicao_km:.2f})" for p in pontos_tvm
        )
        info_c = lista_c if lista_c else "ao longo do trecho"

    base_tvm = (
        f"Hipóteses do TVM: s(t) é contínua em [0, {tempo_total_min:.2f}] e derivável em "
        f"(0, {tempo_total_min:.2f}), com s(0)=0 e s({tempo_total_min:.2f})={distancia_km:.0f} km. "
        f"Logo, existe pelo menos um instante c ∈ (0, T) com v(c) = v_méd = {velocidade_media_kmh:.2f} km/h "
        f"({info_c})."
    )

    if garantido_por_tvm:
        if modo_perfil == MODO_PERFIL_CONSTANTE:
            complemento = (
                f"Perfil Constante (mínimo garantido pelo TVM): mesmo na trajetória sem picos "
                f"(v(t) = v_méd = {velocidade_media_kmh:.2f} km/h e a(t) = 0), todo o percurso de "
                f"{distancia_km:.0f} km ocorre acima do limite de {limite_kmh:.1f} km/h."
            )
        else:
            complemento = (
                f"Perfil Oscilatório Simulado (didático): os pontos críticos (v'(t)=0) e a "
                f"integração numérica ilustram variação com pico de {velocidade_max_kmh:.2f} km/h "
                f"em t={tempo_vmax_min:.2f} min (km {pos_vmax_km:.2f}) e {len(trechos_excesso)} "
                f"trecho(s) acima do limite."
            )
        return (
            f"Status: INFRAÇÃO COMPROVADA (TVM).\n"
            f"{base_tvm}\n"
            f"Conclusão pelo TVM: Como v_méd ({velocidade_media_kmh:.2f} km/h) > v_limite "
            f"({limite_kmh:.1f} km/h), pelo Teorema do Valor Médio existe necessariamente pelo menos "
            f"um instante c ∈ (0, T) em que v(c) = v_méd > v_limite, comprovando a infração.\n"
            f"{complemento}"
        )

    base_regular = (
        f"Status: REGULAR / SEM INFRAÇÃO COMPROVADA.\n"
        f"{base_tvm}\n"
        f"Conclusão pelo TVM (v_méd ≤ v_limite): Dispondo apenas dos horários de entrada e saída nos dois "
        f"pórticos (s(0)=0 e s(T)={distancia_km:.0f} km), o TVM garante apenas v(c) = {velocidade_media_kmh:.2f} km/h "
        f"≤ {limite_kmh:.1f} km/h. Existem infinitas trajetórias compatíveis com a mesma integral "
        f"(inclusive velocidade constante igual a v_méd); apenas v_méd > v_limite permite autuação via TVM."
    )

    if modo_perfil == MODO_PERFIL_CONSTANTE:
        return (
            f"{base_regular}\n"
            f"Perfil Constante (mínimo garantido pelo TVM): v(t) = {velocidade_media_kmh:.2f} km/h e "
            f"a(t) = 0 em todo o percurso, confirmando a viabilidade de travessia integralmente dentro do limite."
        )

    if trechos_excesso:
        return (
            f"{base_regular}\n"
            f"Simulação didática (perfil oscilatório): Embora a trajetória oscilatória didática simulada "
            f"ultrapasse o limite em {len(trechos_excesso)} trecho(s) hipotético(s) (pico simulado de "
            f"{velocidade_max_kmh:.2f} km/h em t={tempo_vmax_min:.2f} min, km {pos_vmax_km:.2f}), esses "
            f"excessos são meramente ilustrativos de pontos críticos e integral — sem comprovação de infração."
        )

    return (
        f"{base_regular}\n"
        f"Simulação didática (perfil oscilatório): A análise dos pontos críticos (v'(t)=0) indicou "
        f"máximo global simulado de {velocidade_max_kmh:.2f} km/h em t={tempo_vmax_min:.2f} min "
        f"(km {pos_vmax_km:.2f}), também abaixo do limite de {limite_kmh:.1f} km/h."
    )


def descricoes_graficos_relatorio(resultado: ResultadoAnalise | None = None) -> list[tuple[str, str]]:
    """Retorna título e legenda explicativa coerente com o TVM e o modo de perfil para cada gráfico."""
    if resultado is not None and resultado.modo_perfil == MODO_PERFIL_CONSTANTE:
        desc_excesso_v = (
            "Toda a curva v(t) = v_méd permanece acima da linha tracejada do limite, comprovando a infração pelo TVM."
            if resultado.infracao
            else "A linha constante v(t) = v_méd permanece integralmente abaixo ou igual ao limite da via, ilustrando que não há infração comprovada."
        )
        return [
            (
                "Gráfico 1 — Posição ao longo do tempo s(t)",
                "Mostra a trajetória de velocidade constante s(t) = (v_méd/60)·t de 0 a 13 km, coincidente com a reta secante do Teorema do Valor Médio.",
            ),
            (
                "Gráfico 2 — Velocidade instantânea v(t)",
                f"Exibe o perfil constante v(t) = v_méd (mínimo garantido pelo TVM, sem picos artificiais). {desc_excesso_v}",
            ),
            (
                "Gráfico 3 — Velocidade por posição na rodovia v(s)",
                "Mostra a velocidade constante ao longo dos 13 km do trecho em comparação com o limite regulamentar.",
            ),
            (
                "Gráfico 4 — Aceleração instantânea a(t)",
                "No perfil constante (v(t) = v_méd), a derivada v'(t) = a(t) é identicamente nula em todo o trajeto.",
            ),
        ]

    if resultado is not None and not resultado.infracao and resultado.trechos_excesso:
        desc_v2 = (
            "Exibe a curva oscilatória didática simulada. As faixas em âmbar destacam trechos de excesso hipotético da simulação (sem comprovação de infração, pois v_méd ≤ v_limite)."
        )
        desc_v3 = (
            "Mostra onde a simulação didática apresenta picos hipotéticos ao longo dos 13 km. Como v_méd ≤ v_limite, não há infração comprovada pelo TVM."
        )
    elif resultado is not None and resultado.infracao:
        desc_v2 = (
            "Exibe a curva didática simulada v(t) e destaca em vermelho os trechos acima do limite; como v_méd > v_limite, o excesso de velocidade é comprovado pelo TVM."
        )
        desc_v3 = (
            "Mostra a variação simulada de velocidade por quilômetro (0 a 13 km), com infração comprovada pelo TVM pois v_méd > v_limite."
        )
    else:
        desc_v2 = (
            "Mostra a velocidade instantânea v(t) ao longo da travessia. Apenas quando v_méd > v_limite há infração comprovada pelo TVM; faixas em perfil simulado com v_méd ≤ v_limite são apenas hipotéticas."
        )
        desc_v3 = (
            "Mostra em quais quilômetros do percurso (0 a 13 km) a curva simulada acelerou ou reduziu em comparação com o limite da via."
        )

    return [
        (
            "Gráfico 1 — Posição ao longo do tempo s(t)",
            "Mostra a distância percorrida (de 0 a 13 km) minuto a minuto na trajetória didática simulada e compara com a reta secante de velocidade constante (v_méd).",
        ),
        (
            "Gráfico 2 — Velocidade instantânea v(t)",
            desc_v2,
        ),
        (
            "Gráfico 3 — Velocidade por posição na rodovia v(s)",
            desc_v3,
        ),
        (
            "Gráfico 4 — Aceleração instantânea a(t)",
            "Mostra os momentos de ganho de velocidade (aceleração positiva), redução (negativa) e pontos críticos (a(t) = 0) no modelo didático.",
        ),
    ]


def gerar_relatorio_texto(resultado: ResultadoAnalise) -> str:
    """Formata um relatório completo em texto simples coerente com o Teorema do Valor Médio."""
    tempo_mmss = formatar_minutos_para_mmss(resultado.tempo_total_min)
    tempo_exc_mmss = formatar_minutos_para_mmss(resultado.tempo_excesso_min)
    nome_perfil = (
        "Perfil Constante (Mínimo garantido pelo TVM: v(t) = v_méd)"
        if resultado.modo_perfil == MODO_PERFIL_CONSTANTE
        else "Perfil Oscilatório Simulado (Didático)"
    )

    if resultado.infracao:
        situacao = (
            "INFRAÇÃO COMPROVADA (TVM) — A velocidade média excedeu o limite da via "
            "(v_méd > v_limite); pelo Teorema do Valor Médio, existe c ∈ (0, T) com "
            "v(c) = v_méd > v_limite."
        )
        if resultado.modo_perfil == MODO_PERFIL_CONSTANTE:
            resumo_excessos = (
                f"No perfil constante (v(t) = v_méd), todo o percurso de "
                f"{resultado.distancia_excesso_km:.3f} km (100.0%) durante "
                f"{resultado.tempo_excesso_min:.2f} min ({tempo_exc_mmss}) ocorre acima do limite."
            )
        else:
            resumo_excessos = (
                f"Infração comprovada pelo TVM (v_méd > v_limite). Na simulação oscilatória didática, "
                f"o perfil excedeu o limite em {len(resultado.trechos_excesso)} trecho(s), somando "
                f"{resultado.distancia_excesso_km:.3f} km ({resultado.percentual_excesso:.1f}% do trajeto) "
                f"durante {resultado.tempo_excesso_min:.2f} min ({tempo_exc_mmss})."
            )
        titulo_secao_2 = "2. TRECHOS ACIMA DO LIMITE (INFRAÇÃO COMPROVADA VIA TVM)"
        texto_sem_trechos = "  Nenhum trecho registrado."
    elif resultado.trechos_excesso:
        situacao = (
            "REGULAR / SEM INFRAÇÃO COMPROVADA — A velocidade média permaneceu dentro do limite "
            "da via (v_méd ≤ v_limite), não sendo possível comprovar infração via TVM."
        )
        resumo_excessos = (
            f"Sem infração comprovada (v_méd ≤ v_limite). Apenas na simulação oscilatória didática "
            f"ocorreram {len(resultado.trechos_excesso)} trecho(s) hipotético(s) acima do limite, "
            f"somando {resultado.distancia_excesso_km:.3f} km ({resultado.percentual_excesso:.1f}% do trajeto) "
            f"durante {resultado.tempo_excesso_min:.2f} min ({tempo_exc_mmss}) — sem valor de autuação."
        )
        titulo_secao_2 = "2. TRECHOS HIPOTÉTICOS ACIMA DO LIMITE (SIMULAÇÃO DIDÁTICA — SEM INFRAÇÃO)"
        texto_sem_trechos = "  Nenhum trecho ultrapassou o limite."
    else:
        situacao = (
            "REGULAR / SEM INFRAÇÃO COMPROVADA — A velocidade média manteve-se dentro do limite "
            "permitido (v_méd ≤ v_limite)."
        )
        resumo_excessos = (
            "Nenhum trecho do percurso apresentou velocidade acima do limite da via."
        )
        titulo_secao_2 = "2. TRECHOS COM EXCESSO DE VELOCIDADE"
        texto_sem_trechos = "  Nenhum trecho ultrapassou o limite de velocidade permitido."

    linhas = [
        "========================================================================",
        f"  {TITULO_PROGRAMA.upper()}",
        "========================================================================",
        "",
        "1. RESUMO DA ANÁLISE",
        "------------------------------------------------------------------------",
        f"O veículo de placa {resultado.placa} ({resultado.formato_placa}) percorreu o trecho",
        f"monitorado de {resultado.distancia_total_km:.2f} km em {resultado.tempo_total_min:.2f} minutos ({tempo_mmss}).",
        "",
    ]
    if resultado.horario_entrada and resultado.horario_saida:
        linhas.extend(
            [
                f"Horário de entrada     : {resultado.horario_entrada}",
                f"Horário de saída       : {resultado.horario_saida}",
                f"Tempo de travessia     : {resultado.tempo_total_min:.2f} min ({tempo_mmss})",
            ]
        )
    vel_max_rotulo = (
        "Velocidade constante   "
        if resultado.modo_perfil == MODO_PERFIL_CONSTANTE
        else "Vel. máx. (simulada)   "
    )
    vel_max_detalhe = (
        f"{resultado.velocidade_max_kmh:.2f} km/h (constante em todo o percurso)"
        if resultado.modo_perfil == MODO_PERFIL_CONSTANTE
        else (
            f"{resultado.velocidade_max_kmh:.2f} km/h "
            f"(pico simulado aos {resultado.tempo_vmax_min:.2f} min, próximo ao km {resultado.pos_vmax_km:.2f})"
        )
    )
    linhas.extend(
        [
            f"Modo de perfil         : {nome_perfil}",
            f"Situação               : {situacao}",
            f"Limite da via          : {resultado.limite_kmh:.1f} km/h",
            f"Velocidade média       : {resultado.velocidade_media_kmh:.2f} km/h",
            f"{vel_max_rotulo}: {vel_max_detalhe}",
            "",
            f"Trechos em excesso     : {resumo_excessos}",
            "",
            titulo_secao_2,
            "------------------------------------------------------------------------",
        ]
    )

    if resultado.trechos_excesso:
        linhas.extend(
            [
                f"{'Trecho':<7} | {'Início (km | min)':<19} | {'Fim (km | min)':<19} | {'Duração':<9} | {'Distância':<10} | {'Vel. Máx.':<10}",
                "-" * 84,
            ]
        )
        for idx, tr in enumerate(resultado.trechos_excesso, start=1):
            ini_str = f"{tr.pos_inicio_km:.2f} km | {tr.tempo_inicio_min:.2f}m"
            fim_str = f"{tr.pos_fim_km:.2f} km | {tr.tempo_fim_min:.2f}m"
            dur_str = f"{tr.duracao_min:.2f} min"
            dist_str = f"{tr.distancia_km:.3f} km"
            vmax_str = f"{tr.velocidade_max_kmh:.1f} km/h"
            linhas.append(
                f"{idx:<7} | {ini_str:<19} | {fim_str:<19} | {dur_str:<9} | {dist_str:<10} | {vmax_str:<10}"
            )
    else:
        linhas.append(texto_sem_trechos)

    linhas.extend(
        [
            "",
            "3. DESCRIÇÃO DOS GRÁFICOS",
            "------------------------------------------------------------------------",
        ]
    )
    for titulo_g, legenda_g in descricoes_graficos_relatorio(resultado):
        linhas.append(f"  * {titulo_g}: {legenda_g}")

    linhas.extend(
        [
            "",
            "4. DETALHES TÉCNICOS",
            "------------------------------------------------------------------------",
            (
                f"Fórmulas aplicadas: v_méd = Δs / Δt = {resultado.distancia_total_km:.0f} / "
                f"({resultado.tempo_total_min:.2f}/60) = {resultado.velocidade_media_kmh:.2f} km/h; "
                "v(t) = 60 · s'(t); a(t) = v'(t); distância acima do limite no modelo = ∫ v(t)/60 dt nos intervalos em que v(t) > limite."
            ),
            "",
            "TEOREMA DO VALOR MÉDIO (TVM):",
            resultado.explicacao_calculo,
            "",
            "Pontos onde v(c) = v_méd:",
        ]
    )

    if resultado.modo_perfil == MODO_PERFIL_CONSTANTE:
        linhas.append(
            f"  Todos os instantes c ∈ (0, {resultado.tempo_total_min:.2f} min) satisfazem "
            f"v(c) = {resultado.velocidade_media_kmh:.2f} km/h (ex.: c = {resultado.tempo_total_min / 2.0:.4f} min, "
            f"km {resultado.distancia_total_km / 2.0:.4f})."
        )
    else:
        for idx, p in enumerate(resultado.pontos_tvm, start=1):
            linhas.append(
                f"  {idx}. c = {p.tempo_min:.4f} min ({formatar_minutos_para_mmss(p.tempo_min)}) "
                f"| posição s(c) = {p.posicao_km:.4f} km | v(c) = {p.velocidade_kmh:.2f} km/h"
            )

    linhas.append("")
    linhas.append("Pontos críticos da velocidade (v'(t) = 0):")
    if resultado.modo_perfil == MODO_PERFIL_CONSTANTE:
        linhas.append("  No perfil constante, v'(t) = a(t) = 0 em todo o intervalo [0, T].")
    elif resultado.pontos_criticos:
        for idx, pc in enumerate(resultado.pontos_criticos, start=1):
            linhas.append(
                f"  {idx}. t = {pc.tempo_min:.3f} min | km {pc.posicao_km:.3f} | "
                f"v(t) = {pc.velocidade_kmh:.2f} km/h | v''(t) = {pc.derivada_segunda:.2f} "
                f"-> {pc.classificacao}"
            )
    else:
        linhas.append("  Nenhum ponto crítico interior encontrado.")

    linhas.extend(
        [
            "",
            "Observação: Apenas v_méd > v_limite comprova infração pelo TVM com dados de dois pórticos.",
            "O perfil oscilatório é uma simulação determinística baseada na placa para fins didáticos.",
            "========================================================================",
        ]
    )
    return "\n".join(linhas)
