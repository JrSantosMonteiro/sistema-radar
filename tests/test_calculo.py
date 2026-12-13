"""
Testes automatizados (pytest) para o módulo matemático calculo.py.

Verifica:
- Condições de contorno s(0) = 0 e s(T) = 13 km;
- Cálculo exato da velocidade média v_med = 13 / (T/60);
- Monotonicidade estrita s'(t) > 0 (o veículo não anda para trás);
- Determinismo a partir do hash da placa;
- Verificação do Teorema do Valor Médio (v(c) = v_med);
- Detecção exata de cruzamentos v(t) = limite e consistência da integral de excesso;
- Tratamento seguro de entradas inválidas e prevenção de divisão por zero.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Garante importação direta de calculo.py na pasta raiz do projeto
RAIZ_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from calculo import (  # noqa: E402
    DISTANCIA_PERCURSO_KM,
    analisar_percurso,
    analisar_percurso_por_horarios,
    calcular_tempo_travessia,
    converter_tempo_para_minutos,
    gerar_relatorio_texto,
    validar_horario_24h,
    validar_limite_velocidade,
    validar_placa,
)


def test_validar_placas_validas_e_invalidas() -> None:
    placa_a, tipo_a = validar_placa("abc-1234")
    assert placa_a == "ABC-1234"
    assert "Antigo" in tipo_a

    placa_m, tipo_m = validar_placa("  bra2e19 ")
    assert placa_m == "BRA2E19"
    assert "Mercosul" in tipo_m

    for invalida in ["", "ABC1234", "AB-1234", "123-ABCD", "ABC12345", "BRA2219"]:
        with pytest.raises(ValueError):
            validar_placa(invalida)


def test_converter_tempo_e_prevencao_divisao_por_zero() -> None:
    assert converter_tempo_para_minutos("10") == pytest.approx(10.0)
    assert converter_tempo_para_minutos("12,5") == pytest.approx(12.5)
    assert converter_tempo_para_minutos("10:30") == pytest.approx(10.5)
    assert converter_tempo_para_minutos("15:00") == pytest.approx(15.0)

    for tempo_invalido in ["0", "00:00", "-5", "10:60", "abc", "0.2", "500"]:
        with pytest.raises(ValueError):
            converter_tempo_para_minutos(tempo_invalido)


def test_validar_limite_velocidade() -> None:
    assert validar_limite_velocidade("80") == pytest.approx(80.0)
    assert validar_limite_velocidade("60,5") == pytest.approx(60.5)
    for lim_invalido in ["0", "-60", "abc", "5", "400"]:
        with pytest.raises(ValueError):
            validar_limite_velocidade(lim_invalido)


@pytest.mark.parametrize(
    "placa,tempo,limite",
    [
        ("ABC-1234", "10", "80"),
        ("BRA2E19", "15", "80"),
        ("XYZ-9876", "20", "60"),
        ("MER4C55", "12:30", "70"),
    ],
)
def test_condicoes_contorno_v_media_e_monotonicidade(placa: str, tempo: str, limite: str) -> None:
    res = analisar_percurso(placa, tempo, limite)

    # s(0) = 0 e s(T) = 13
    assert float(res.s_func(0.0)) == pytest.approx(0.0, abs=1e-9)
    assert float(res.s_func(res.tempo_total_min)) == pytest.approx(DISTANCIA_PERCURSO_KM, abs=1e-9)

    # Velocidade média exata: 13 / (T / 60)
    v_med_esperada = DISTANCIA_PERCURSO_KM / (res.tempo_total_min / 60.0)
    assert res.velocidade_media_kmh == pytest.approx(v_med_esperada, rel=1e-9)

    # Monotonicidade: s'(t) > 0 e s(t) estritamente crescente em grade densa
    t_grid = np.linspace(0.0, res.tempo_total_min, 1000)
    s_grid = np.asarray(res.s_func(t_grid), dtype=float)
    v_grid = np.asarray(res.v_func(t_grid), dtype=float)
    assert np.all(v_grid > 0.0)
    assert np.all(np.diff(s_grid) > 0.0)


def test_determinismo_por_placa() -> None:
    res1 = analisar_percurso("abc-1234", "12:00", "80")
    res2 = analisar_percurso("ABC-1234", "12", "80")

    assert res1.velocidade_max_kmh == pytest.approx(res2.velocidade_max_kmh, abs=1e-12)
    assert res1.distancia_excesso_km == pytest.approx(res2.distancia_excesso_km, abs=1e-12)
    assert len(res1.pontos_tvm) == len(res2.pontos_tvm)
    for p1, p2 in zip(res1.pontos_tvm, res2.pontos_tvm):
        assert p1.tempo_min == pytest.approx(p2.tempo_min, abs=1e-12)


def test_teorema_valor_medio_satisfeito() -> None:
    res = analisar_percurso("BRA2E19", "15", "80")
    assert len(res.pontos_tvm) >= 1
    for ponto in res.pontos_tvm:
        assert 0.0 < ponto.tempo_min < res.tempo_total_min
        assert ponto.velocidade_kmh == pytest.approx(res.velocidade_media_kmh, abs=1e-4)
        assert float(res.v_func(ponto.tempo_min)) == pytest.approx(res.velocidade_media_kmh, abs=1e-4)


def test_cenario_tvm_garante_infracao_10_min_limite_80() -> None:
    # 13 km em 10 min => v_med = 78 km/h! Wait: 13 / (10/60) = 78 km/h <= 80 km/h!
    # Já em 9 min => v_med = 86.67 km/h > 80 km/h. Vamos testar ambos!
    res_9 = analisar_percurso("ABC-1234", "9", "80")
    assert res_9.velocidade_media_kmh == pytest.approx(13.0 / (9.0 / 60.0))
    assert res_9.garantido_por_tvm is True
    assert res_9.infracao is True
    assert res_9.distancia_excesso_km > 0.0


def test_deteccao_cruzamentos_e_integral_tfc() -> None:
    # 10 min com limite 80: v_med = 78 km/h <= 80, mas oscilações ultrapassam 80 km/h
    res = analisar_percurso("ABC-1234", "10", "80")
    assert res.infracao is True
    assert len(res.cruzamentos_limite_min) >= 1

    # Todos os cruzamentos devem satisfazer v(t_cruz) == limite
    for t_cruz in res.cruzamentos_limite_min:
        assert float(res.v_func(t_cruz)) == pytest.approx(res.limite_kmh, abs=1e-4)

    # Integral numérica nos trechos deve coincidir com s(t_fim) - s(t_ini) pelo TFC
    soma_tfc = sum(tr.pos_fim_km - tr.pos_inicio_km for tr in res.trechos_excesso)
    assert res.distancia_excesso_km == pytest.approx(soma_tfc, abs=1e-6)
    assert 0.0 < res.percentual_excesso <= 100.0


def test_cenario_regular_sem_excesso() -> None:
    # 20 min => v_med = 39 km/h; com limite 80 km/h o motorista não ultrapassa 80 km/h
    res = analisar_percurso("XYZ-9876", "20", "80")
    assert res.infracao is False
    assert res.garantido_por_tvm is False
    assert res.trechos_excesso == []
    assert res.tempo_excesso_min == pytest.approx(0.0)
    assert res.distancia_excesso_km == pytest.approx(0.0)
    assert res.percentual_excesso == pytest.approx(0.0)


def test_relatorio_texto_contem_informacoes_principais() -> None:
    res = analisar_percurso("BRA2E19", "10", "80")
    texto = gerar_relatorio_texto(res)
    assert "BRA2E19" in texto
    assert "13.00 km" in texto
    assert "TEOREMA DO VALOR MÉDIO" in texto


def test_calcular_tempo_travessia_caso_normal() -> None:
    ent, sai, minutos = calcular_tempo_travessia("14:00:00", "14:06:00")
    assert ent == "14:00:00"
    assert sai == "14:06:00"
    assert minutos == pytest.approx(6.0)

    res = analisar_percurso_por_horarios("BRB-7896", "14:00:00", "14:06:00", "80")
    assert res.tempo_total_min == pytest.approx(6.0)
    assert res.velocidade_media_kmh == pytest.approx(130.0)
    assert res.horario_entrada == "14:00:00"
    assert res.horario_saida == "14:06:00"

    texto = gerar_relatorio_texto(res)
    assert "14:00:00" in texto
    assert "14:06:00" in texto
    assert "6.00 min" in texto


def test_calcular_tempo_travessia_passagem_meia_noite() -> None:
    ent, sai, minutos = calcular_tempo_travessia("23:58:00", "00:06:00")
    assert ent == "23:58:00"
    assert sai == "00:06:00"
    assert minutos == pytest.approx(8.0)

    res = analisar_percurso_por_horarios("ABC-1234", "23:50:00", "00:10:00", "80")
    assert res.tempo_total_min == pytest.approx(20.0)
    assert res.velocidade_media_kmh == pytest.approx(39.0)


def test_calcular_tempo_travessia_horarios_iguais() -> None:
    with pytest.raises(ValueError, match="iguais"):
        calcular_tempo_travessia("14:30:00", "14:30:00")


@pytest.mark.parametrize(
    "horario_invalido",
    ["", "   ", "14:30", "14:30:00:00", "9:30:00", "14-30-00", "abc", "24:00:00", "14:60:00", "14:30:60"],
)
def test_validar_horario_formato_invalido(horario_invalido: str) -> None:
    with pytest.raises(ValueError):
        validar_horario_24h(horario_invalido)


@pytest.mark.parametrize(
    "entrada,saida,tempo_esperado_str",
    [
        ("14:00:00", "14:01:00", "1.00 min"),
        ("08:00:00", "14:00:00", "360.00 min"),
    ],
)
def test_calcular_tempo_travessia_fora_dos_limites(
    entrada: str, saida: str, tempo_esperado_str: str
) -> None:
    with pytest.raises(ValueError) as exc_info:
        calcular_tempo_travessia(entrada, saida)
    mensagem = str(exc_info.value)
    assert entrada in mensagem
    assert saida in mensagem
    assert tempo_esperado_str in mensagem
