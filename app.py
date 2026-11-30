from collections import Counter
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
import pickle

BASE = Path(__file__).resolve().parent
MODELOS_DIR = BASE / "modelos"

CLASES = {
    0: "Comestible",
    1: "Venenoso",
}

# Mismos códigos numéricos con los que se entrenaron los .pkl
ATRIBUTOS = [
    {
        "nombre": "cap-shape",
        "etiqueta": "Forma del sombrero",
        "opciones": [
            (0, "Convexa (x)"),
            (1, "Campana (b)"),
            (2, "Hundida (s)"),
            (3, "Plana (f)"),
            (4, "Nudosa (k)"),
            (5, "Cónica (c)"),
        ],
    },
    {
        "nombre": "cap-surface",
        "etiqueta": "Superficie del sombrero",
        "opciones": [
            (0, "Lisa (s)"),
            (1, "Escamosa (y)"),
            (2, "Fibrosa (f)"),
            (3, "Con surcos (g)"),
        ],
    },
    {
        "nombre": "cap-color",
        "etiqueta": "Color del sombrero",
        "opciones": [
            (0, "Café (n)"),
            (1, "Amarillo (y)"),
            (2, "Blanco (w)"),
            (3, "Gris (g)"),
            (4, "Rojo (e)"),
            (5, "Rosa (p)"),
            (6, "Beige (b)"),
            (7, "Morado (u)"),
            (8, "Canela (c)"),
            (9, "Verde (r)"),
        ],
    },
    {
        "nombre": "bruises",
        "etiqueta": "Moretones",
        "opciones": [
            (0, "Sí (t)"),
            (1, "No (f)"),
        ],
    },
    {
        "nombre": "odor",
        "etiqueta": "Olor",
        "opciones": [
            (0, "Picante (p)"),
            (1, "Almendra (a)"),
            (2, "Anís (l)"),
            (3, "Ninguno (n)"),
            (4, "Fétido (f)"),
            (5, "Creosota (c)"),
            (6, "Pescado (y)"),
            (7, "Especiado (s)"),
            (8, "Mohoso (m)"),
        ],
    },
    {
        "nombre": "gill-spacing",
        "etiqueta": "Espacio entre láminas",
        "opciones": [
            (0, "Cerrado (c)"),
            (1, "Apretado (w)"),
        ],
    },
    {
        "nombre": "gill-size",
        "etiqueta": "Tamaño de láminas",
        "opciones": [
            (0, "Estrecha (n)"),
            (1, "Ancha (b)"),
        ],
    },
    {
        "nombre": "gill-color",
        "etiqueta": "Color de láminas",
        "opciones": [
            (0, "Negro (k)"),
            (1, "Café (n)"),
            (2, "Gris (g)"),
            (3, "Rosa (p)"),
            (4, "Blanco (w)"),
            (5, "Chocolate (h)"),
            (6, "Morado (u)"),
            (7, "Rojo (e)"),
            (8, "Beige (b)"),
            (9, "Verde (r)"),
            (10, "Amarillo (y)"),
            (11, "Naranja (o)"),
        ],
    },
    {
        "nombre": "ring-type",
        "etiqueta": "Tipo de anillo",
        "opciones": [
            (0, "Colgante (p)"),
            (1, "Evanescente (e)"),
            (2, "Grande (l)"),
            (3, "Acampanado (f)"),
            (4, "Ninguno (n)"),
        ],
    },
    {
        "nombre": "spore-print-color",
        "etiqueta": "Color de la esporada",
        "opciones": [
            (0, "Negro (k)"),
            (1, "Café (n)"),
            (2, "Morado (u)"),
            (3, "Chocolate (h)"),
            (4, "Blanco (w)"),
            (5, "Verde (r)"),
            (6, "Naranja (o)"),
            (7, "Amarillo (y)"),
            (8, "Beige (b)"),
        ],
    },
]

MODELOS = [
    ("Arbol", "Árbol de decisión", MODELOS_DIR / "Arbol.pkl"),
    ("KNN_1", "KNN 1", MODELOS_DIR / "KNN_1.pkl"),
    ("SVM", "SVM", MODELOS_DIR / "SVM.pkl"),
]


def cargar_modelos():
    cargados = []
    for clave, etiqueta, ruta in MODELOS:
        with open(ruta, "rb") as archivo:
            cargados.append((clave, etiqueta, pickle.load(archivo)))
    return cargados


modelos = cargar_modelos()
app = Flask(__name__)


def predecir(observacion):
    fila = pd.DataFrame([observacion])
    votos = []
    for clave, etiqueta, modelo in modelos:
        clase = int(modelo.predict(fila)[0])
        votos.append(
            {
                "clave": clave,
                "etiqueta": etiqueta,
                "clase": clase,
                "nombre_clase": CLASES[clase],
            }
        )

    conteo = Counter(voto["clase"] for voto in votos)
    clase_final, votos_ganadores = conteo.most_common(1)[0]
    return {
        "votos": votos,
        "conteo": [
            {"clase": clase, "nombre_clase": CLASES[clase], "votos": cantidad}
            for clase, cantidad in conteo.most_common()
        ],
        "clase_final": clase_final,
        "nombre_final": CLASES[clase_final],
        "votos_ganadores": votos_ganadores,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    resultado = None
    seleccion = {}
    error = None

    if request.method == "POST":
        try:
            observacion = {}
            for atributo in ATRIBUTOS:
                valor = int(request.form[atributo["nombre"]])
                codigos = {opcion[0] for opcion in atributo["opciones"]}
                if valor not in codigos:
                    raise ValueError(atributo["etiqueta"])
                observacion[atributo["nombre"]] = valor
                seleccion[atributo["nombre"]] = valor
            resultado = predecir(observacion)
        except (KeyError, ValueError):
            error = "Revisa los atributos: cada campo debe tener un valor del listado."

    return render_template(
        "index.html",
        atributos=ATRIBUTOS,
        seleccion=seleccion,
        resultado=resultado,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
