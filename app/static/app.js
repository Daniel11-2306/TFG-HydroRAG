const $ = (id) => document.getElementById(id);
const formulario = $("formulario"), pregunta = $("pregunta"), boton = $("consultar");
let listo = false, ocupado = false, contador = 0;

// Todo el texto se inserta con textContent: nada de HTML proveniente del modelo o de los PDF.
function el(etiqueta, props = {}, ...hijos) {
  const nodo = Object.assign(document.createElement(etiqueta), props);
  nodo.append(...hijos.filter((h) => h !== null && h !== undefined));
  return nodo;
}

const MOTIVOS = {
  sin_evidencia: "Ningún fragmento de los documentos se relaciona lo suficiente con la pregunta.",
  modelo_se_abstiene: "El modelo revisó los fragmentos y no encontró el dato que pides.",
  verificacion_fallida: "Se generó un borrador, pero sus citas o cifras no se pudieron comprobar. Por eso no se muestra.",
};

const enlacePdf = (documento, pagina) =>
  `/documentos/${encodeURIComponent(documento)}${pagina ? `#page=${pagina}` : ""}`;

function actualizarBoton() {
  boton.disabled = !listo || ocupado;
  boton.textContent = ocupado ? "Consultando…" : "Consultar";
}

function mostrarEstado(tipo, texto) {
  $("estado").dataset.tipo = tipo;
  $("estado").textContent = texto;
}

async function cargarEstado(primera = true) {
  try {
    const datos = await (await fetch("/api/estado")).json();
    if (primera) {
      $("proveedor").replaceChildren(...datos.proveedores.map((p) => el("option", {
        value: p.id, disabled: !p.disponible,
        textContent: p.disponible ? `${p.id} (${p.modelo})` : `${p.id} (falta la clave)`,
        selected: p.id === datos.proveedor_defecto,
      })));
    }
    if (datos.error) return mostrarEstado("error", datos.error);
    if (!datos.listo) {
      mostrarEstado("cargando", "Cargando modelos…");
      return setTimeout(() => cargarEstado(false), 2000);
    }
    listo = true;
    const total = datos.documentos.reduce((s, d) => s + d.chunks, 0);
    mostrarEstado("listo", `${datos.documentos.length} documentos y ${total} fragmentos listos`);
    $("documentos").replaceChildren(...datos.documentos.map((d) => el("li", {},
      el("a", { href: enlacePdf(d.nombre), target: "_blank", rel: "noopener", textContent: d.titulo }),
      el("small", { textContent: `${d.paginas} páginas` }))));
    actualizarBoton();
  } catch {
    mostrarEstado("error", "No hay conexión con el servidor");
    setTimeout(() => cargarEstado(primera), 3000);
  }
}

function tarjetaFuente(f, citas, idBase) {
  const articulo = el("article", { className: `fuente${citas.length ? " citado" : ""}`, id: `${idBase}-${f.n}`, tabIndex: -1 });
  const impresa = f.etiqueta && f.etiqueta !== String(f.pagina) ? ` (impresa: ${f.etiqueta})` : "";
  articulo.append(
    el("div", { className: "fuente-cabecera" },
      el("span", { className: "numero", textContent: f.n }),
      el("p", { className: "fuente-titulo", textContent: f.titulo })),
    el("div", { className: "fuente-datos" },
      el("span", { textContent: `Página ${f.pagina} del PDF${impresa}` }),
      el("span", { textContent: `Relevancia ${Math.round(f.puntaje * 100)} %` }),
      el("a", { href: enlacePdf(f.documento, f.pagina), target: "_blank", rel: "noopener", textContent: "Abrir en el PDF" })),
    ...citas.map((c) => el("blockquote", { textContent: `«${c.cita}»` })),
    el("details", {}, el("summary", { textContent: "Ver el texto completo del fragmento" }),
      el("pre", { textContent: f.texto })));
  return articulo;
}

function panelEvidencia(datos, idBase) {
  if (!datos.fragmentos.length) return null;
  const citasDe = (n) => datos.abstencion ? [] : datos.citas.filter((c) => c.fragmento === n);
  const ordenados = [...datos.fragmentos].sort((a, b) => (citasDe(b.n).length > 0) - (citasDe(a.n).length > 0));
  const columna = el("div", { className: "columna", role: "group", ariaLabel: "Fragmentos según relevancia" });
  for (const f of ordenados) {
    const estrato = el("button", {
      type: "button", textContent: f.n,
      className: `estrato${citasDe(f.n).length ? " citado" : ""}`,
      title: `Fragmento ${f.n}: página ${f.pagina}, ${f.titulo}`,
    });
    estrato.style.flexGrow = Math.max(f.puntaje, 0.08);
    estrato.addEventListener("click", () => {
      const destino = $(`${idBase}-${f.n}`);
      destino.scrollIntoView({ block: "center" });
      destino.focus({ preventScroll: true });
      destino.classList.add("resaltada");
      setTimeout(() => destino.classList.remove("resaltada"), 1600);
    });
    columna.append(estrato);
  }
  const leyenda = datos.abstencion
    ? "Estos fragmentos se revisaron, pero ninguno sostiene una respuesta."
    : "En azul, los fragmentos citados. El grosor de cada estrato indica su relevancia.";
  return el("div", { className: "evidencia" }, columna,
    el("div", { className: "fuentes" },
      el("h3", { textContent: datos.abstencion ? "Fragmentos revisados" : "Evidencia" }),
      el("p", { className: "leyenda", textContent: leyenda }),
      ...ordenados.map((f) => tarjetaFuente(f, citasDe(f.n), idBase))));
}

function sello(tipo, texto) {
  const nodo = el("span", { className: "sello", textContent: texto });
  nodo.dataset.tipo = tipo;
  return nodo;
}

function pintar(tarjeta, datos) {
  const idBase = `c${++contador}`;
  const partes = [
    el("h2", { textContent: datos.pregunta }),
    sello(datos.abstencion ? "abstencion" : "ok", datos.abstencion ? "Sin respuesta en los documentos" : "Citas y cifras comprobadas"),
    el("p", { className: "respuesta", textContent: datos.respuesta }),
    datos.abstencion ? el("p", { className: "nota", textContent: MOTIVOS[datos.motivo] || "" }) : null,
    el("p", { className: "nota", textContent: `Modelo ${datos.modelo}. Tiempo: ${datos.segundos_total} s.` }),
    panelEvidencia(datos, idBase),
  ];
  tarjeta.replaceChildren(...partes.filter(Boolean));
}

formulario.addEventListener("submit", async (evento) => {
  evento.preventDefault();
  const texto = pregunta.value.trim();
  if (!listo || ocupado) return;
  if (texto.length < 3) return pregunta.focus();
  ocupado = true;
  actualizarBoton();
  $("ejemplos").hidden = true;
  const tarjeta = el("article", { className: "consulta" },
    el("h2", { textContent: texto }),
    el("p", { className: "esperando", textContent: "Buscando en los documentos y comprobando la respuesta. Con un modelo local puede tardar." }));
  $("historial").prepend(tarjeta);
  try {
    const r = await fetch("/api/preguntar", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pregunta: texto, proveedor: $("proveedor").value }),
    });
    const datos = await r.json();
    if (!r.ok) throw new Error(datos.error);
    pintar(tarjeta, datos);
    pregunta.value = "";
  } catch (error) {
    tarjeta.replaceChildren(el("h2", { textContent: texto }),
      sello("error", "No se pudo completar la consulta"),
      el("p", { className: "nota", textContent: error.message || "Revisa que el servidor siga activo." }));
  } finally {
    ocupado = false;
    actualizarBoton();
  }
});

pregunta.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) formulario.requestSubmit();
});
for (const b of document.querySelectorAll("#ejemplos button")) {
  b.addEventListener("click", () => { pregunta.value = b.textContent; pregunta.focus(); });
}
if (window.matchMedia("(max-width: 860px)").matches) $("panel-corpus").open = false;
cargarEstado();
