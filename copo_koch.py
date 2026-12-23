"""
El copo de Koch como progresión geométrica
==========================================

Construye el copo paso a paso, MIDE el dibujo en cada iteración (cuenta lados,
suma longitudes y calcula el área) y compara lo medido con las fórmulas.

    Magnitud          Término en la iteración n         Razón
    nº de lados       N(n) = 3 · 4^n                    4
    longitud de lado  l(n) = L · (1/3)^n                1/3
    perímetro         P(n) = 3L · (4/3)^n               4/3  > 1 -> crece sin límite
    área añadida      a(n) = (A0/3) · (4/9)^(n-1)       4/9  < 1 -> la suma converge
    área total        A(n) = A0 + a(1) + ... + a(n)     no es progresión: es una suma
                      A(infinito) = A0 + (A0/3)/(1 - 4/9) = 8/5 · A0

Uso:
    pip install numpy matplotlib
    python copo_koch.py                          ventana con deslizadores
    python copo_koch.py --lado 9                 cambia el lado inicial
    python copo_koch.py --guardar koch.png -n 4  guarda una imagen y termina
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

N_MAX = 7  # en la iteración 7 el copo ya tiene 49 152 lados

AZUL, NARANJA = "#257de0", "#f47230"
TINTA, GRIS, REJILLA = "#191919", "#666666", "#e6e6e6"
plt.rcParams["font.family"] = "DejaVu Sans"  # viene incluida con matplotlib


# ---------------------------------------------------------------- geometría
# Cada vértice es un número complejo x + iy: girar 60° es multiplicar por e^(iπ/3).

def triangulo(lado):
    """Vértices del triángulo equilátero inicial, centrado en el origen."""
    radio = lado / np.sqrt(3)
    return radio * np.exp(1j * np.radians([90, 210, 330]))


def siguiente(vertices):
    """Sustituye cada lado  ____  por  _/\\_  (4 lados, 3 veces más cortos)."""
    tercio = (np.roll(vertices, -1) - vertices) / 3
    p1 = vertices + tercio
    pico = p1 + tercio * np.exp(-1j * np.pi / 3)  # giro hacia fuera
    p2 = vertices + 2 * tercio
    return np.column_stack([vertices, p1, pico, p2]).ravel()


def medir(vertices):
    """Mide la figura sin usar ninguna fórmula de progresiones."""
    lados = np.abs(np.roll(vertices, -1) - vertices)
    x, y = vertices.real, vertices.imag
    area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return len(lados), lados.mean(), lados.sum(), area


def simular(lado):
    """Devuelve las figuras 0..N_MAX y sus medidas."""
    figuras = [triangulo(lado)]
    for _ in range(N_MAX):
        figuras.append(siguiente(figuras[-1]))
    num, largo, perimetro, area = map(np.array, zip(*map(medir, figuras)))
    return figuras, {
        "lados": num, "largo": largo, "perimetro": perimetro, "area": area,
        "anadida": np.diff(area, prepend=np.nan),  # en n = 0 no se añade nada
    }


def formulas(lado):
    """Los mismos valores, calculados con el término general de cada progresión."""
    n = np.arange(N_MAX + 1)
    a0 = np.sqrt(3) / 4 * lado**2
    anadida = a0 / 3 * (4 / 9) ** (n - 1.0)
    anadida[0] = np.nan
    return {
        "lados": 3 * 4**n,
        "largo": lado * (1 / 3) ** n,
        "perimetro": 3 * lado * (4 / 3) ** n,
        "anadida": anadida,
        "area": a0 * (8 / 5 - 3 / 5 * (4 / 9) ** n),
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
    return valores[n] / valores[n - 1] if n > 0 else np.nan


def imprimir_tabla(lado):
    _, m = simular(lado)
    f = formulas(lado)
    print(f"\nCopo de Koch con lado inicial L = {num(float(lado), 2)}\n")
    print(f"{'n':>2}{'lados':>9}{'long. lado':>13}{'perímetro':>12}{'razón':>9}"
          f"{'área añadida':>15}{'razón':>9}{'área total':>13}")
    for n in range(N_MAX + 1):
        print(f"{n:>2}{num(m['lados'][n]):>9}{num(m['largo'][n]):>13}"
              f"{num(m['perimetro'][n]):>12}{num(razon(m['perimetro'], n)):>9}"
              f"{num(m['anadida'][n]):>15}{num(razon(m['anadida'], n)):>9}"
              f"{num(m['area'][n]):>13}")
    coincide = all(np.allclose(m[k], f[k], equal_nan=True) for k in f)
    print(f"\nLímite del área: 8/5 · A0 = {num(1.6 * m['area'][0])}")
    print("¿Lo medido coincide con las fórmulas?", "Sí" if coincide else "NO", "\n")


# ------------------------------------------------------------------ dibujo

class Simulacion:
    def __init__(self, lado, n):
        self.fig = plt.figure(figsize=(13, 7.6), facecolor="white")
        self.fig.suptitle("El copo de Koch como progresión geométrica",
                          x=0.03, ha="left", fontsize=17, weight="bold", color=TINTA)
        self.ax_copo = self.fig.add_axes([0.02, 0.15, 0.42, 0.73])
        self.ax_per = self.fig.add_axes([0.51, 0.53, 0.20, 0.31])
        self.ax_area = self.fig.add_axes([0.77, 0.53, 0.20, 0.31])
        self.ax_tabla = self.fig.add_axes([0.48, 0.13, 0.50, 0.30])

        self.s_n = Slider(self.fig.add_axes([0.13, 0.05, 0.28, 0.03]), "Iteración n ",
                          0, N_MAX, valinit=n, valstep=1, valfmt="%d", color=AZUL)
        self.s_lado = Slider(self.fig.add_axes([0.61, 0.05, 0.28, 0.03]), "Lado inicial L ",
                             1, 10, valinit=lado, valstep=0.5, color=AZUL)
        self.s_n.on_changed(self.actualizar)
        self.s_lado.on_changed(self.actualizar)
        self.fig.canvas.mpl_connect("key_press_event", self.tecla)
        self.actualizar()

    def tecla(self, evento):
        """Las flechas izquierda y derecha cambian de iteración."""
        paso = {"right": 1, "left": -1}.get(evento.key, 0)
        if paso:
            self.s_n.set_val(int(np.clip(self.s_n.val + paso, 0, N_MAX)))

    def actualizar(self, _=None):
        n, lado = int(self.s_n.val), float(self.s_lado.val)
        self.s_lado.valtext.set_text(num(lado, 1))
        figuras, medido = simular(lado)
        teoria = formulas(lado)
        self.dibujar_copo(figuras, n, lado)
        self.dibujar_grafica(self.ax_per, medido["perimetro"], teoria["perimetro"], n,
                             "Perímetro: crece sin límite", "razón 4/3 > 1")
        self.dibujar_grafica(self.ax_area, medido["area"], teoria["area"], n,
                             "Área total: tiene límite", "lo que se añade: razón 4/9 < 1",
                             limite=1.6 * medido["area"][0])
        self.dibujar_tabla(medido, teoria, n)
        self.fig.canvas.draw_idle()

    def dibujar_copo(self, figuras, n, lado):
        ax = self.ax_copo
        ax.clear()
        actual = figuras[n]
        if n > 0:  # la figura nueva debajo y la anterior encima: asoma lo añadido
            previa = figuras[n - 1]
            ax.fill(actual.real, actual.imag, color=NARANJA, lw=0, label="Añadido en este paso")
            ax.fill(previa.real, previa.imag, color=AZUL, lw=0, label="Figura anterior")
        else:
            ax.fill(actual.real, actual.imag, color=AZUL, lw=0, label="Triángulo inicial")
        borde = np.append(actual, actual[0])
        ax.plot(borde.real, borde.imag, color=TINTA, lw=max(0.3, 1.2 - 0.15 * n))
        r = lado * 0.62
        ax.set(xlim=(-r, r), ylim=(-r, r), aspect="equal")
        ax.axis("off")
        ax.set_title(f"Iteración {n}", fontsize=13, color=TINTA)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2,
                  frameon=False, labelcolor=TINTA)

    def dibujar_grafica(self, ax, medido, teoria, n, titulo, subtitulo, limite=None):
        ax.clear()
        x = np.arange(N_MAX + 1)
        ax.plot(x, teoria, color="#b5b5b5", lw=2, label="fórmula", zorder=1)
        ax.scatter(x[: n + 1], medido[: n + 1], s=45, color=AZUL, edgecolor="white",
                   linewidth=1, label="medido", zorder=3)
        ax.annotate(num(medido[n], 2), (n, medido[n]), textcoords="offset points",
                    xytext=(0, 9) if limite is None else (0, -17),
                    ha="center", color=TINTA, weight="bold")
        tope = teoria.max() if limite is None else limite
        if limite is not None:
            ax.axhline(limite, color=GRIS, lw=1.2, ls="--")
            ax.text(N_MAX + 0.4, limite * 1.02, f"límite = 8/5 · A₀ = {num(limite, 2)}",
                    ha="right", va="bottom", color=GRIS, fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set(xlim=(-0.6, N_MAX + 0.6), ylim=(0, tope * 1.18), xticks=x)
        ax.set_xlabel("iteración n", color=GRIS)
        ax.set_title(titulo, loc="left", fontsize=12, color=TINTA, weight="bold", pad=22)
        ax.text(0, 1.03, subtitulo, transform=ax.transAxes, color=GRIS, fontsize=9.5)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
        ax.grid(axis="y", color=REJILLA, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GRIS, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b5b5b5")
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=TINTA)

    def dibujar_tabla(self, medido, teoria, n):
        ax = self.ax_tabla
        ax.clear()
        ax.axis("off")
        filas = [
            ("Número de lados", "lados", "3 · 4ⁿ", "4"),
            ("Longitud del lado", "largo", "L · (1/3)ⁿ", "1/3 ≈ 0,3333"),
            ("Perímetro", "perimetro", "3L · (4/3)ⁿ", "4/3 ≈ 1,3333"),
            ("Área añadida", "anadida", "(A₀/3) · (4/9)ⁿ⁻¹", "4/9 ≈ 0,4444"),
            ("Área total", "area", "A₀ + lo añadido", "no constante"),
        ]
        celdas = [[nombre, num(medido[k][n]), formula, num(teoria[k][n]),
                   num(razon(medido[k], n)), r]
                  for nombre, k, formula, r in filas]
        tabla = ax.table(
            cellText=celdas, bbox=[0, 0, 1, 1], cellLoc="right",
            colLabels=["Magnitud", "Medido", "Fórmula", "Valor",
                       "Razón med.", "Razón teór."],
            colWidths=[0.20, 0.14, 0.21, 0.14, 0.135, 0.175])
        tabla.auto_set_font_size(False)
        tabla.set_fontsize(9)
        for (fila, col), celda in tabla.get_celld().items():
            celda.visible_edges = "B"
            celda.set_edgecolor(REJILLA)
            celda.get_text().set_color(GRIS if fila == 0 else TINTA)
            if fila == 0:
                celda.get_text().set_weight("bold")
            if col in (0, 2):
                celda.set_text_props(ha="left"); celda._loc = "left"


def main():
    p = argparse.ArgumentParser(description="El copo de Koch como progresión geométrica")
    p.add_argument("--lado", type=float, default=1, help="lado inicial L, de 1 a 10")
    p.add_argument("-n", type=int, default=3, help=f"iteración inicial, de 0 a {N_MAX}")
    p.add_argument("--guardar", metavar="IMAGEN", help="guarda una imagen en vez de abrir la ventana")
    a = p.parse_args()
    if not 1 <= a.lado <= 10:
        p.error("--lado debe estar entre 1 y 10")
    if not 0 <= a.n <= N_MAX:
        p.error(f"-n debe estar entre 0 y {N_MAX}")

    imprimir_tabla(a.lado)
    sim = Simulacion(a.lado, a.n)
    if a.guardar:
        sim.fig.savefig(a.guardar, dpi=130)
    else:
        plt.show()


if __name__ == "__main__":
    main()
