"""Informe HTML autónomo de la atribución por oclusión en el test."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def guardar_informe(ruta, casos, palabras_por_bloque, ventana):
    """Guarda el informe sin depender de un servidor ni de recursos externos."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    datos = {"casos": casos, "palabras": palabras_por_bloque, "ventana": ventana}
    # El analizador HTML reconoce </script> incluso dentro de un bloque de datos JSON.
    contenido = json.dumps(datos, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    documento = PLANTILLA.replace("__DATOS_JSON__", contenido.replace("<", r"\u003c"))
    archivo = NamedTemporaryFile(mode="w", encoding="utf-8", dir=ruta.parent, suffix=".tmp", delete=False)
    temporal = Path(archivo.name)
    try:
        with archivo:
            archivo.write(documento)
        temporal.replace(ruta)
    finally:
        temporal.unlink(missing_ok=True)


PLANTILLA = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Atribución de autor en el test</title>
<style>
:root {color-scheme:light; --ink:#19252e; --muted:#52636d; --line:#cbd4d8; --paper:#fff; --base:#f3f5f4}
* {box-sizing:border-box}
body {margin:0; background:var(--base); color:var(--ink); font:1rem/1.5 "Inter",system-ui,sans-serif}
[hidden] {display:none!important}
main {max-width:76rem; margin:0 auto; padding:2.4rem clamp(1rem,4vw,3rem) 4rem}
h1,h2,h3,p,dl,ol {margin:0}
h1 {font:normal clamp(1.95rem,4.5vw,3.8rem)/1.08 "PT Serif",Georgia,serif; letter-spacing:-.035em}
h2 {font:normal 1.65rem/1.2 "PT Serif",Georgia,serif}
h3,summary {font-size:1.04rem; font-weight:650}
.sub,.hint,dt {color:var(--muted)}
.sub {margin:.5rem 0 1.6rem; font-size:.96rem}
.controls,.card {background:var(--paper); border:1px solid var(--line); border-radius:.6rem}
.controls {display:flex; align-items:end; flex-wrap:wrap; gap:.85rem 1rem; padding:1rem 1.3rem}
.field {display:grid; gap:.35rem}
.field label,dt {font-size:.84rem; font-weight:600}
.picker {flex:1; min-width:min(100%,13rem)}
button,select {font:inherit; color:inherit; border:1px solid #aebdc4; background:white;
  padding:.38rem .63rem; border-radius:.3rem; height:2.35rem}
button {cursor:pointer}
button:disabled {opacity:.45;cursor:default}
button:not(:disabled):hover {background:#e8eff2}
input {accent-color:#196389}
:focus-visible {outline:3px solid #196389;outline-offset:2px}
.checkbox {display:flex;align-items:center;gap:.32rem;min-height:2.35rem}
.nav {display:flex;gap:.35rem}
.count {margin:.65rem .15rem 1rem; font-size:.9rem; color:var(--muted)}
.card {padding:clamp(1rem,3vw,2.2rem)}
.casehead {display:flex;align-items:center;justify-content:space-between;gap:1rem}
#pasaje-id {overflow-wrap:anywhere}
#estado {font-size:.84rem;font-weight:650;border:1px solid var(--line);border-radius:.3rem;padding:.13rem .5rem}
#estado.error {color:#893e17;border-color:#d6a989}
dl {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,10rem),1fr));
  gap:.9rem; border-bottom:1px solid var(--line); padding:1.4rem 0}
dd {margin:.12rem 0 0; overflow-wrap:anywhere; font-weight:600}
#mapa {padding-top:1.25rem}
.legend {display:flex; flex-wrap:wrap; gap:.4rem 1.2rem; margin:.6rem 0; font-size:.9rem}
.legend span {display:flex; align-items:center;gap:.38rem}
.key {width:1rem;height:.85rem;display:inline-block;border:1px solid #9faab0;border-radius:.15rem}
.blue {background:#8cbedc}.orange {background:#e8ab85}
.hint {font-size:.89rem}
#texto {white-space:pre-wrap; overflow-wrap:anywhere; font:1.1rem/1.85 "PT Serif",Georgia,serif;
  margin:1.15rem 0; tab-size:4; unicode-bidi:plaintext}
.fragmento {cursor:help; box-decoration-break:clone; -webkit-box-decoration-break:clone}
.fragmento:hover,.fragmento:focus-visible {outline:2px solid #425762; outline-offset:1px}
.fuera {color:#596970}
.fuera.inicio {border-inline-start:2px dashed #82929a;padding-inline-start:.1em}
.signo {text-decoration:underline double #643d73; text-underline-offset:.14em}
#lectura {display:block;min-height:2.6rem;background:var(--base);color:#354752;
  padding:.6rem .8rem;border-radius:.25rem;font-size:.92rem;font-variant-numeric:tabular-nums}
.foot {margin-top:1.3rem;border-top:1px solid var(--line);padding-top:1rem}
#reglas {padding-left:1.5rem;margin-top:.4rem}
#reglas li {margin:.15rem 0}
details {margin-top:1.3rem}
summary {cursor:pointer}
details p {margin:.5rem 0 0;color:var(--muted);max-width:75ch}
#vacio {padding:1.25rem;border:1px dashed var(--line);border-radius:.4rem}
@media(max-width:40rem) {main {padding-top:1.4rem}.controls {padding:.8rem} .picker {flex-basis:100%}}
</style>
</head>
<body>
<main>
<header>
<h1>Atribución de autor en el test</h1>
<p class="sub"><span id="resumen"></span> · entrenamiento_32B_prueba</p>
</header>
<section class="controls" aria-label="Explorar predicciones">
  <div class="field"><label for="escenario">Respuestas disponibles por pregunta</label>
    <select id="escenario"><option value="1">1 · pasaje aislado</option><option>2</option><option>3</option>
    <option selected>18</option></select></div>
  <label class="checkbox"><input type="checkbox" id="errores"> Solo errores</label>
  <div class="field picker"><label for="pasaje">Pasaje de test</label><select id="pasaje"></select></div>
  <div class="nav"><button type="button" id="anterior" aria-label="Pasaje anterior">← Anterior</button>
    <button type="button" id="siguiente" aria-label="Pasaje siguiente">Siguiente →</button></div>
</section>
<p class="count" id="contador" aria-live="polite"></p>
<p id="vacio" hidden>No hay pasajes para este filtro.</p>
<article class="card" id="ficha" hidden>
  <div class="casehead"><h2 id="pasaje-id"></h2><span id="estado"></span></div>
  <dl><div><dt>Modelo predicho</dt><dd id="predicho"></dd></div><div><dt>Rival</dt><dd id="rival"></dd></div>
    <div><dt>Autor real</dt><dd id="real"></dd></div><div><dt>Margen antes de vetos</dt><dd id="margen"></dd></div></dl>
  <section id="mapa" aria-label="Influencia de los fragmentos">
    <h3>Influencia de cada fragmento</h3>
    <div class="legend"><span><i class="key blue"></i>Apoya al predicho (+)</span>
      <span><i class="key orange"></i>Apoya al rival (−)</span></div>
    <p class="hint" id="escala"></p><p class="hint" id="limite" hidden></p>
    <div id="texto" dir="auto" lang="und"></div><output id="lectura" aria-live="off"></output>
  </section>
  <section class="foot"><h3>Vetos tipográficos</h3><div id="vetos"></div></section>
  <details class="foot"><summary>Cómo se calcula el mapa</summary>
    <p id="metodo"></p>
    <p>Se vuelven a calcular las etapas que dependen de la lectura de Qwen, incluida la agrupación contextual.
    Se conservan las lecturas de los demás pasajes, los votos de GLM y 8B, las señales de estilo y la secuencia
    de categorías gramaticales (POS).</p>
    <p>El margen es la puntuación del predicho menos la del rival antes de los vetos. El rival es el otro autor
    mejor puntuado entre los permitidos al terminar las reglas. Ambos autores se mantienen fijos al retirar fragmentos.
    La influencia de un fragmento es el margen original menos el margen al retirarlo. Los vetos se comprueban
    sobre el texto original completo.</p>
  </details>
</article>
<noscript>Activa JavaScript en el navegador para explorar el informe.</noscript>
</main>
<script type="application/json" id="datos">__DATOS_JSON__</script>
<script>
"use strict";
const {casos, palabras, ventana} = JSON.parse(document.getElementById("datos").textContent);
const el = id => document.getElementById(id);
const numero = new Intl.NumberFormat("es-ES", {maximumSignificantDigits: 4});
const conSigno = valor => valor > 0 ? "+" + numero.format(valor) : numero.format(valor);
const seleccion = el("pasaje");
const escenario = el("escenario");
let visibles = [];
el("resumen").textContent = casos.length === 1 ? "1 pasaje" : casos.length + " pasajes";
const longitud = palabras === 1 ? "una palabra" : "unas " + palabras + " palabras";
el("metodo").textContent = "Se retiran sucesivamente fragmentos de " + longitud +
  " de los primeros " + ventana + " tokens. Cada retirada parte de la misma lectura original.";

function regla(veto) {
  return "«" + veto.signo.replaceAll(" ", "␠") + "» descarta " + veto.antes + " y da paso a " + veto.despues;
}

function posicionesVetos(texto, vetos) {
  const marcas = [];
  for (const veto of vetos) {
    for (let i = texto.indexOf(veto.signo); i >= 0; i = texto.indexOf(veto.signo, i + 1)) {
      marcas.push({inicio: i, fin: i + veto.signo.length, etiqueta: regla(veto)});
    }
  }
  return marcas;
}

function pintarTramo(nodo, texto, inicio, fin, marcas) {
  if (inicio >= fin) return;
  const cortes = new Set([inicio, fin]);
  const activas = marcas.filter(m => m.inicio < fin && m.fin > inicio);
  for (const marca of activas) {
    cortes.add(Math.max(inicio, marca.inicio));
    cortes.add(Math.min(fin, marca.fin));
  }
  const orden = [...cortes].sort((a,b) => a-b);
  for (let j = 0; j < orden.length - 1; j++) {
    const izq = orden[j], der = orden[j+1];
    const literal = texto.slice(izq, der);
    const reglas = activas.filter(m => m.inicio <= izq && izq < m.fin);
    if (!reglas.length) {
      nodo.append(document.createTextNode(literal));
      continue;
    }
    const subrayado = document.createElement("span");
    subrayado.className = "signo";
    subrayado.title = reglas.map(m => m.etiqueta).join(" · ");
    subrayado.textContent = literal;
    nodo.append(subrayado);
  }
}

function pintarMapa(caso, info, k) {
  const zona = el("texto"), texto = caso.texto, marcas = posicionesVetos(texto, info.vetos);
  zona.replaceChildren();
  // Los offsets de Python cuentan caracteres Unicode y los de JavaScript unidades UTF-16.
  const offsets = [0];
  for (const caracter of texto) offsets.push(offsets[offsets.length-1] + caracter.length);
  const finVisible = offsets[caso.fin_visible];
  const magnitudes = caso.bloques.map(b => b.deltas[k]).filter(Number.isFinite).map(Math.abs);
  const maximo = Math.max(0, ...magnitudes);
  el("escala").textContent = magnitudes.length ? "La intensidad en este pasaje va de 0 a " +
    numero.format(maximo) + " puntos de margen en valor absoluto." : "Faltan fragmentos con una oclusión evaluable.";
  el("limite").hidden = finVisible >= texto.length;
  el("limite").textContent = "La línea discontinua marca el final de la ventana de Qwen. El texto posterior aparece sin color.";
  el("lectura").textContent = "Toca, enfoca o pasa el cursor por un fragmento para consultar el cambio de margen.";
  let anterior = 0;
  caso.bloques.forEach((bloque, indice) => {
    const inicio = offsets[bloque.inicio], fin = offsets[bloque.fin];
    pintarTramo(zona, texto, anterior, inicio, marcas);
    const parte = document.createElement("span");
    parte.className = "fragmento";
    parte.tabIndex = 0;
    const delta = bloque.deltas[k];
    const encabezado = "Fragmento " + (indice + 1) + " de " + caso.bloques.length + ". ";
    let detalle;
    if (Number.isFinite(delta)) {
      const color = delta >= 0 ? "44,132,187" : "212,109,48";
      const intensidad = maximo ? .56 * Math.abs(delta) / maximo : 0;
      parte.style.backgroundColor = "rgba(" + color + "," + intensidad + ")";
      const apoyo = delta > 0 ? info.predicho : info.rival;
      detalle = encabezado + "Influencia " + conSigno(delta) + ". " +
        (delta === 0 ? "El margen se mantiene." : "Apoya a " + apoyo + ".") +
        " Al retirarlo, el margen queda en " + conSigno(info.margen - delta) + ".";
    } else {
      detalle = encabezado + "Sin medida. Retirarlo dejaría la entrada sin tokens.";
    }
    parte.title = detalle;
    parte.setAttribute("aria-description", detalle);
    for (const evento of ["focus", "mouseenter", "click"]) {
      parte.addEventListener(evento, () => { el("lectura").textContent = detalle; });
    }
    pintarTramo(parte, texto, inicio, fin, marcas);
    zona.append(parte);
    anterior = fin;
  });
  pintarTramo(zona, texto, anterior, finVisible, marcas);
  if (finVisible < texto.length) {
    const cola = document.createElement("span");
    cola.className = "fuera inicio";
    cola.title = "Fuera de la ventana del lector Qwen";
    pintarTramo(cola, texto, finVisible, texto.length, marcas);
    zona.append(cola);
  }
}

function mostrar() {
  const posicion = seleccion.selectedIndex, total = visibles.length;
  el("ficha").hidden = !total;
  el("vacio").hidden = !!total;
  el("anterior").disabled = posicion <= 0;
  el("siguiente").disabled = posicion < 0 || posicion >= total - 1;
  el("contador").textContent = total ? "Pasaje " + (posicion+1) + " de " + total +
    (el("errores").checked ? " con predicción incorrecta" : "") : "0 pasajes";
  if (!total) return;
  const caso = casos[visibles[posicion]], k = escenario.value, info = caso.escenarios[k];
  el("pasaje-id").textContent = "Pasaje " + caso.id;
  el("predicho").textContent = info.predicho;
  el("rival").textContent = info.rival;
  el("real").textContent = caso.real;
  el("margen").textContent = numero.format(info.margen);
  const error = caso.real !== info.predicho;
  el("estado").textContent = error ? "Error" : "Acierto";
  el("estado").classList.toggle("error", error);
  pintarMapa(caso, info, k);
  el("vetos").replaceChildren();
  if (info.vetos.length) {
    const lista = document.createElement("ol");
    lista.id = "reglas";
    for (const veto of info.vetos) {
      const li = document.createElement("li");
      li.textContent = regla(veto) + ".";
      lista.append(li);
    }
    el("vetos").append(lista);
    const nota = document.createElement("p");
    nota.className = "hint";
    nota.textContent = "El subrayado doble señala las apariciones de los signos que activaron estas reglas. ␠ representa un espacio.";
    el("vetos").append(nota);
  } else {
    el("vetos").textContent = "Ninguna regla cambió el candidato.";
  }
}

function filtrar() {
  const indiceAnterior = visibles[seleccion.selectedIndex];
  const k = escenario.value, soloErrores = el("errores").checked;
  visibles = [];
  seleccion.replaceChildren();
  const opciones = document.createDocumentFragment();
  casos.forEach((caso, indice) => {
    if (soloErrores && caso.real === caso.escenarios[k].predicho) return;
    visibles.push(indice);
    opciones.append(new Option(String(caso.id), String(indice)));
  });
  seleccion.append(opciones);
  seleccion.disabled = !visibles.length;
  if (visibles.includes(indiceAnterior)) seleccion.value = String(indiceAnterior);
  mostrar();
}

escenario.addEventListener("change", filtrar);
el("errores").addEventListener("change", filtrar);
seleccion.addEventListener("change", mostrar);
for (const [id, paso] of [["anterior", -1], ["siguiente", 1]]) {
  el(id).addEventListener("click", () => { seleccion.selectedIndex += paso; mostrar(); });
}
filtrar();
</script>
</body>
</html>
"""
