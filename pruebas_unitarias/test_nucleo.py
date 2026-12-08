from rag.generator import ABSTENCION, generar
from rag.hybrid import BM25, fusion_rrf
from rag.llm import extraer_json
from rag.loader import formatear_tabla, limpiar_texto
from rag.splitter import dividir_tabla, dividir_texto
from rag.texto import numeros, tokenizar, variantes_numero
from rag.verifier import Fragmento, cita_presente, evaluar_calculo, verificar
from pruebas_unitarias.comun import LLMGuion

TEXTO = ("El acuífero del Valle presenta una recarga media anual de 515.4 hm3 y una "
         "extracción de 1,250.5 hm3 por año, según el balance de 2010.")
FRAG = [Fragmento(1, "a.pdf", "Balance del Valle", 4, "4", TEXTO, 0.9)]
CITA = [{"fragmento": 1, "cita": "una recarga media anual de 515.4 hm3"}]


def test_numeros_y_tokens():
    assert "1250.5" in variantes_numero("1,250.5")
    assert "12.5" in variantes_numero("12,5")
    assert numeros("concentración de NO3 en hm3 del D03") == []
    assert numeros("son 1 250 pozos")[0][1] >= {"1250"}
    assert tokenizar("¿Acuíferos?") == tokenizar("acuifero")


def test_citas():
    assert cita_presente("recarga media anual de 515.4 hm3", TEXTO)
    assert cita_presente("RECARGA MEDIA\nanual de 515.4 hm3", TEXTO)
    assert not cita_presente("recarga media anual de 999.9 hm3", TEXTO)
    assert not cita_presente("el nivel freático desciende dos metros", TEXTO)
    fuente = "Se concluye que el agua no es potable según la norma oficial mexicana vigente."
    assert not cita_presente("que el agua es potable según la norma oficial mexicana vigente", fuente)


def test_verificar():
    p = "¿Cuál es la recarga?"
    assert verificar("La recarga es de 515,4 hm3 [1].", CITA, [], p, FRAG).ok
    assert not verificar("La recarga es de 600 hm3.", CITA, [], p, FRAG).ok
    assert not verificar("La recarga es alta.", [], [], p, FRAG).ok
    # un numero que solo esta en la pregunta no queda respaldado
    assert not verificar("Sí, son 777 hm3.", CITA, [], "¿Son 777 hm3?", FRAG).ok


def test_calculos():
    cita = [{"fragmento": 1, "cita": TEXTO}]
    ok = verificar("El déficit es de 735.1 hm3.", cita, ["1,250.5 - 515.4"], "¿Déficit?", FRAG)
    assert ok.ok, ok.problemas
    assert not verificar("El déficit es de 900 hm3.", cita, ["1,250.5 - 515.4"], "?", FRAG).ok
    assert evaluar_calculo("__import__('os')", set()) is None
    assert evaluar_calculo("100 * 100", {"5"}) is None
    assert evaluar_calculo("700 + 200", {"515.4"}) is None


def test_generar_responde_reintenta_y_se_abstiene():
    buena = {"hay_informacion": True, "citas": CITA, "calculos": [], "respuesta": "515.4 hm3"}
    mala = {**buena, "respuesta": "600 hm3"}
    r = generar(LLMGuion(mala, buena, {"respaldada": True, "problema": ""}), "¿Recarga?", FRAG)
    assert not r.abstencion and r.respuesta == "515.4 hm3"
    r = generar(LLMGuion(mala, mala), "¿Recarga?", FRAG)
    assert r.abstencion and r.motivo == "verificacion_fallida" and r.respuesta == ABSTENCION
    r = generar(LLMGuion({"hay_informacion": False}), "¿Otra cosa?", FRAG)
    assert r.motivo == "modelo_se_abstiene"
    no = {"respaldada": False, "problema": "otro año"}
    assert generar(LLMGuion(buena, no, buena, no), "¿Recarga en 1990?", FRAG).abstencion
    assert generar(LLMGuion("sin json", "tampoco"), "?", FRAG).abstencion


def test_json_con_ruido():
    assert extraer_json('<think>{"a":0}</think> Claro:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extraer_json("nada") is None


def test_busqueda_y_division():
    bm = BM25([("1", "calidad del agua en Mérida"), ("2", "recarga con qochas en León")])
    assert bm.buscar("qochas", 5) == ["2"]
    assert fusion_rrf([["a", "b"], ["b", "c"]])[0] == "b"
    bloques = dividir_texto(("Una frase sobre el acuífero. " * 200), 500, 80)
    assert len(bloques) > 5 and max(map(len, bloques)) <= 500
    tabla = "Pozo | Nitratos\n" + "\n".join(f"P{i} | {i}.5" for i in range(200))
    assert all(b.startswith("Pozo | Nitratos") for b in dividir_tabla(tabla, 400))
    assert limpiar_texto("acuí-\nfero") == "acuífero"
    assert formatear_tabla([["Pozo", "Nitratos mg/L"], ["P1", "45.2"], ["P2", "12.0"]])
    assert formatear_tabla([["x" * 200, "y" * 200], ["z" * 200, ""]]) is None
