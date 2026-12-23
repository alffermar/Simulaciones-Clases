"""
El dragón de Heighway como progresión geométrica
================================================

Es la curva que sale al doblar una tira de papel por la mitad n veces, siempre
hacia el mismo lado, y abrir cada doblez a 90°. Aquí se dibuja siempre con los
extremos a la misma distancia D: en cada paso, cada tramo se cambia por los dos
catetos de un triángulo rectángulo isósceles, alternando el lado.

El programa MIDE el dibujo en cada iteración y lo compara con las fórmulas.

    Magnitud             Término en la iteración n      Razón
    nº de tramos         N(n) = 2^n                     2
    longitud de tramo    l(n) = D · (1/√2)^n            1/√2 < 1 -> tiende a 0
    longitud total       T(n) = D · (√2)^n              √2   > 1 -> crece sin límite
    área de un cuadrado  c(n) = (D²/2) · (1/2)^n        1/2
    área total           A(n) = N(n) · c(n) = D²/2      1        -> constante
    pliegues             1 + 2 + 4 + ... = 2^n - 1      no es progresión: es una suma

El "cuadrado" de un tramo es el que tiene ese tramo como diagonal. El dragón no
repite ningún tramo, así que los cuadrados no se solapan y sus áreas se suman.

Uso:
    pip install numpy matplotlib
    python dragon_heighway.py                            ventana con deslizadores
    python dragon_heighway.py --distancia 4              cambia la distancia D
    python dragon_heighway.py --guardar dragon.png -n 4  guarda una imagen y termina
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.widgets import Slider

N_MAX = 14  # en la iteración 14 el dragón ya tiene 16 384 tramos

AZUL, NARANJA = "#257de0", "#f47230"
TINTA, GRIS, REJILLA = "#191919", "#666666", "#e6e6e6"
plt.rcParams["font.family"] = "DejaVu Sans"  # viene incluida con matplotlib


# ---------------------------------------------------------------- geometría
# Cada vértice es un número complejo x + iy: girar 90° es multiplicar por i.

def siguiente(v):
    """Cambia cada tramo por dos, con el pico a un lado y al otro alternativamente."""
    mitad = np.diff(v) / 2
    lado = np.where(np.arange(len(mitad)) % 2 == 0, 1, -1)
    picos = v[:-1] + mitad + 1j * lado * mitad
    nueva = np.empty(2 * len(v) - 1, dtype=complex)
    nueva[0::2] = v
    nueva[1::2] = picos
    return nueva


def cuadrados(v):
    """Un cuadrado por tramo, con el tramo como diagonal (4 vértices por fila)."""
    mitad = np.diff(v) / 2
    centro = v[:-1] + mitad
    return np.column_stack([v[:-1], centro + 1j * mitad, v[1:], centro - 1j * mitad])


def medir(v):
    """Mide la curva sin usar ninguna fórmula de progresiones."""
    tramos = np.diff(v)
    largos = np.abs(tramos)
    # Un pliegue es un vértice donde la curva cambia de dirección.
    giro = (np.conj(tramos[:-1]) * tramos[1:]).imag
    pliegues = np.count_nonzero(np.abs(giro) > 0.5 * largos[0] ** 2)
    # Área de cada cuadrado por la fórmula del polígono (de Gauss).
    c = cuadrados(v)
    c = c - c.mean(axis=1, keepdims=True)
    areas = 0.5 * np.abs(np.sum((np.conj(c) * np.roll(c, -1, axis=1)).imag, axis=1))
    # Si dos tramos coincidieran, su cuadrado solo se contaría una vez.
    centros = (v[:-1] + v[1:]) / 2 / largos[0]
    claves = np.round(np.column_stack([centros.real, centros.imag]), 3) + 0.0
    _, distintos = np.unique(claves, axis=0, return_index=True)
    return (len(tramos), largos.mean(), largos.sum(), areas.mean(),
            areas[distintos].sum(), pliegues)


CLAVES = ("tramos", "largo", "total", "cuadrado", "area", "pliegues")


def simular(d):
    """Devuelve las curvas 0..N_MAX y sus medidas."""
    curvas = [np.array([0, d], dtype=complex)]
    for _ in range(N_MAX):
        curvas.append(siguiente(curvas[-1]))
    return curvas, dict(zip(CLAVES, map(np.array, zip(*map(medir, curvas)))))


def formulas(d):
    """Los mismos valores, calculados con el término general."""
    n = np.arange(N_MAX + 1)
    return {
        "tramos": 2**n,
        "largo": d * (1 / np.sqrt(2)) ** n,
        "total": d * np.sqrt(2) ** n,
        "cuadrado": d**2 / 2 * (1 / 2) ** n,
        "area": np.full(N_MAX + 1, d**2 / 2),
        "pliegues": 2**n - 1,
    }


# ------------------------------------------------------------------- texto

def num(x, dec=4):
    """Número con coma decimal y espacio de millares; '—' si no existe."""
    if np.isnan(x):
        return "—"
    if isinstance(x, (int, np.integer)):
        dec = 0
    elif 0 < abs(x) < 0.001:
        dec = 6
    return f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")


def razon(valores, n):
    """Cociente entre el término n y el anterior."""
    return valores[n] / valores[n - 1] if n > 0 and valores[n - 1] else np.nan


def imprimir_tabla(d):
    _, m = simular(d)
    f = formulas(d)
    print(f"\nDragón de Heighway con distancia entre extremos D = {num(float(d), 2)}\n")
    print(f"{'n':>2}{'tramos':>9}{'long. tramo':>13}{'long. total':>13}{'razón':>9}"
          f"{'área cuadr.':>13}{'razón':>9}{'área total':>12}{'pliegues':>10}")
    for n in range(N_MAX + 1):
        print(f"{n:>2}{num(m['tramos'][n]):>9}{num(m['largo'][n]):>13}"
              f"{num(m['total'][n]):>13}{num(razon(m['total'], n)):>9}"
              f"{num(m['cuadrado'][n]):>13}{num(razon(m['cuadrado'], n)):>9}"
              f"{num(m['area'][n]):>12}{num(m['pliegues'][n]):>10}")
    coincide = all(np.allclose(m[k], f[k], atol=0) for k in f)
    print("\n¿Lo medido coincide con las fórmulas?", "Sí" if coincide else "NO", "\n")


# ------------------------------------------------------------------ dibujo

class Simulacion:
    def __init__(self, d, n):
        self.fig = plt.figure(figsize=(14, 7.6), facecolor="white")
        self.fig.suptitle("El dragón de Heighway como progresión geométrica",
                          x=0.03, ha="left", fontsize=17, weight="bold", color=TINTA)
        self.ax_dragon = self.fig.add_axes([0.02, 0.17, 0.42, 0.70])
        self.ejes = [self.fig.add_axes([x, 0.53, 0.135, 0.27]) for x in (0.49, 0.665, 0.84)]
        self.ax_tabla = self.fig.add_axes([0.475, 0.13, 0.505, 0.31])
        self.s_n = Slider(self.fig.add_axes([0.13, 0.05, 0.28, 0.03]), "Iteración n",
                          0, N_MAX, valinit=n, valstep=1, color=AZUL, valfmt="%d")
        self.s_d = Slider(self.fig.add_axes([0.62, 0.05, 0.28, 0.03]), "Distancia D",
                          1, 10, valinit=d, valstep=0.5, color=AZUL)
        self.s_n.on_changed(self.actualizar)
        self.s_d.on_changed(self.actualizar)
        self.actualizar()

    def actualizar(self, _=None):
        n, d = int(self.s_n.val), float(self.s_d.val)
        self.s_d.valtext.set_text(num(d, 1))
        curvas, medido = simular(d)
        teoria = formulas(d)
        self.dibujar_dragon(curvas, n, d)
        for ax, clave, titulo, subtitulo in zip(
                self.ejes, ("total", "largo", "area"),
                ("Longitud total", "Longitud del tramo", "Área total"),
                ("razón √2 > 1: crece sin límite", "razón 1/√2 < 1: tiende a 0",
                 "razón 1: constante")):
            self.dibujar_grafica(ax, medido[clave], teoria[clave], n, titulo, subtitulo)
        self.dibujar_tabla(medido, teoria, n)
        self.fig.canvas.draw_idle()

    def dibujar_dragon(self, curvas, n, d):
        ax = self.ax_dragon
        ax.clear()
        v = curvas[n]
        c = cuadrados(v)
        poligonos = np.stack([c.real, c.imag], axis=-1)
        grosor = max(0.4, 2.6 - 0.22 * n)
        if n == 0:
            partes = [(slice(None), slice(None), AZUL, "Tramo inicial")]
        else:  # las dos mitades son el dragón anterior, reducido: por eso la razón es 2
            m = len(v) // 2
            partes = [(slice(0, m), slice(0, m + 1), AZUL, "Dragón anterior, reducido"),
                      (slice(m, None), slice(m, None), NARANJA, "Su copia, girada 90°")]
        for cuadros, tramo, color, nombre in partes:
            ax.add_collection(PolyCollection(poligonos[cuadros], facecolor=color, alpha=0.22, lw=0))
            ax.plot(v[tramo].real, v[tramo].imag, color=color, lw=grosor, label=nombre,
                    solid_joinstyle="round")
        if 0 < n <= 6:  # la curva del paso anterior, para ver cómo se dobla cada tramo
            previa = curvas[n - 1]
            ax.plot(previa.real, previa.imag, color=GRIS, lw=1, ls=":", label="Paso anterior")
        ax.plot([0, d], [0, 0], "o", color=TINTA, ms=5, zorder=4)
        ax.set(xlim=(-0.40 * d, 1.23 * d), ylim=(-0.55 * d, 0.75 * d), aspect="equal")
        ax.axis("off")
        ax.set_title(f"Iteración {n}", fontsize=13, color=TINTA)
        leyenda = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3,
                            frameon=False, labelcolor=TINTA, fontsize=9.5)
        for linea in leyenda.get_lines()[:2]:
            linea.set_linewidth(3)

    def dibujar_grafica(self, ax, medido, teoria, n, titulo, subtitulo):
        ax.clear()
        x = np.arange(N_MAX + 1)
        ax.plot(x, teoria, color="#b5b5b5", lw=2, label="fórmula", zorder=1)
        ax.scatter(x[: n + 1], medido[: n + 1], s=32, color=AZUL, edgecolor="white",
                   linewidth=1, label="medido", zorder=3)
        # El número va al lado que la curva deja libre.
        pendiente = np.sign(np.round(teoria[-1] - teoria[0], 6))
        ax.annotate(num(medido[n], 2), (n, medido[n]), textcoords="offset points",
                    xytext=(-4 * pendiente, 8), color=TINTA, weight="bold",
                    ha={1: "right", 0: "center", -1: "left"}[pendiente] if 1 < n < 12 else "center")
        ax.set(xlim=(-1.2, N_MAX + 1.2), ylim=(0, teoria.max() * 1.25),
               xticks=x[::2])
        ax.set_xlabel("iteración n", color=GRIS)
        ax.set_title(titulo, loc="left", fontsize=11.5, color=TINTA, weight="bold", pad=22)
        ax.text(0, 1.04, subtitulo, transform=ax.transAxes, color=GRIS, fontsize=9)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
        ax.grid(axis="y", color=REJILLA, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GRIS, length=0, labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b5b5b5")
        if ax is self.ejes[2]:  # la leyenda es la misma en las tres gráficas
            ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=TINTA)

    def dibujar_tabla(self, medido, teoria, n):
        ax = self.ax_tabla
        ax.clear()
        ax.axis("off")
        filas = [
            ("Número de tramos", "tramos", "2ⁿ", "2"),
            ("Longitud del tramo", "largo", "D · (1/√2)ⁿ", "1/√2 ≈ 0,7071"),
            ("Longitud total", "total", "D · (√2)ⁿ", "√2 ≈ 1,4142"),
            ("Área de un cuadrado", "cuadrado", "(D²/2) · (1/2)ⁿ", "1/2 = 0,5"),
            ("Área total", "area", "D²/2", "1"),
            ("Pliegues", "pliegues", "1 + 2 + … = 2ⁿ − 1", "no constante"),
        ]
        celdas = [[nombre, num(medido[k][n]), formula, num(teoria[k][n]),
                   num(razon(medido[k], n)), r]
                  for nombre, k, formula, r in filas]
        tabla = ax.table(
            cellText=celdas, bbox=[0, 0, 1, 1], cellLoc="right",
            colLabels=["Magnitud", "Medido", "Fórmula", "Valor",
                       "Razón med.", "Razón teór."],
            colWidths=[0.21, 0.135, 0.205, 0.135, 0.135, 0.18])
        tabla.auto_set_font_size(False)
        tabla.set_fontsize(9)
        for (fila, col), celda in tabla.get_celld().items():
            celda.visible_edges = "B"
            celda.set_edgecolor(REJILLA)
            celda.get_text().set_color(GRIS if fila == 0 else TINTA)
            if fila == 0:
                celda.get_text().set_weight("bold")
            if col in (0, 2):
                celda.set_text_props(ha="left")
                celda._loc = "left"


def main():
    p = argparse.ArgumentParser(description="El dragón de Heighway como progresión geométrica")
    p.add_argument("--distancia", type=float, default=1,
                   help="distancia D entre los extremos, de 1 a 10")
    p.add_argument("-n", type=int, default=10, help=f"iteración inicial, de 0 a {N_MAX}")
    p.add_argument("--guardar", metavar="IMAGEN", help="guarda una imagen en vez de abrir la ventana")
    a = p.parse_args()
    if not 1 <= a.distancia <= 10:
        p.error("--distancia debe estar entre 1 y 10")
    if not 0 <= a.n <= N_MAX:
        p.error(f"-n debe estar entre 0 y {N_MAX}")

    imprimir_tabla(a.distancia)
    sim = Simulacion(a.distancia, a.n)
    if a.guardar:
        sim.fig.savefig(a.guardar, dpi=130)
    else:
        plt.show()


if __name__ == "__main__":
    main()
