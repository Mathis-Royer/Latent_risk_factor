"""Diagrams of docs/pipeline/pipeline.tex.

    python docs/pipeline/figures.py        # writes fig/overview.pdf, fig/vae.pdf, fig/attention.pdf
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

DATA, LEARNED, FIXED, RESULT = "#e8edf3", "#cfe0f1", "#f3ead8", "#dcebd9"


def box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, colour: str, size: float = 7.5) -> None:
    """Rounded box centred on (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=colour,
                                ec="#333333", lw=0.7))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, linespacing=1.25)


def arrow(ax: plt.Axes, a: tuple, b: tuple, text: str = "", side: float = 0.08) -> None:
    """Arrow from a to b, its label beside it."""
    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": "#333333", "shrinkA": 0, "shrinkB": 0})
    if text:
        ax.text((a[0] + b[0]) / 2 + side, (a[1] + b[1]) / 2, text, fontsize=6.5, va="center", color="#444444")


def canvas(w: float, h: float, x: float, y: float) -> tuple:
    """Empty drawing of x by y units."""
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, x), ylim=(0, y))
    ax.axis("off")
    return fig, ax


def legend(ax: plt.Axes, x: float, y: float) -> None:
    """Meaning of the colours."""
    for i, (c, t) in enumerate(((DATA, "données"), (FIXED, "calcul fixe"), (LEARNED, "paramètres appris"),
                                (RESULT, "sortie"))):
        ax.add_patch(plt.Rectangle((x + 2.6 * i, y), 0.25, 0.18, fc=c, ec="#333333", lw=0.5))
        ax.text(x + 2.6 * i + 0.35, y + 0.09, t, fontsize=6.5, va="center")


def overview() -> None:
    """The six stages."""
    fig, ax = canvas(6.5, 1.75, 13, 3.4)
    steps = (("1. Données", "clôture ajustée\nvolume\n(quotidien)", DATA),
             ("2. Univers", "500 titres\nsans trou\n1 260 séances", FIXED),
             ("3. Entrée", "rendements, volumes\nstandardisés\n1 260 × 1 000", FIXED),
             ("4. Modèle", "VAE\nK = 64\nELBO", LEARNED), ("5. Risque", "carte B\nΣ = S(BB′+Ψ)S", RESULT),
             ("6. Portefeuille", "variance, entropie\nachat seul, 5 %\n63 séances", FIXED))
    for i, (title, text, colour) in enumerate(steps):
        x = 1.05 + 2.18 * i
        box(ax, x, 1.75, 1.85, 1.9, text, colour, 6.6)
        ax.text(x, 2.95, title, ha="center", fontsize=7.8, weight="bold")
        if i:
            arrow(ax, (x - 1.25, 1.75), (x - 0.93, 1.75))
    legend(ax, 2.2, 0.15)
    fig.savefig("docs/pipeline/fig/overview.pdf", bbox_inches="tight")


def vae() -> None:
    """One observation is one day of 500 stocks, returns and volumes."""
    fig, ax = canvas(6.5, 3.5, 13, 7)
    box(ax, 1.1, 4.2, 1.7, 2.6, "$x_t$ : 500\nrendements\n\n$v_t$ : 500\nvolumes\n\n(une séance)", DATA)
    box(ax, 3.7, 4.2, 1.8, 2.0, "Linear\n1 000 → 256\nGELU", LEARNED)
    box(ax, 6.2, 5.3, 2.0, 1.0, "Linear 256 → 64\n$\\mu_t$", LEARNED)
    box(ax, 6.2, 3.1, 2.0, 1.0, "Linear 256 → 64\n$\\log\\,\\eta_t^2$", LEARNED)
    box(ax, 8.6, 4.2, 1.7, 1.5, "$z_t=\\mu_t+\\eta_t\\odot\\epsilon$\n\n(64)", FIXED)
    box(ax, 11.65, 4.2, 2.6, 2.6, "Décodeur linéaire\n"
        "$\\hat x_t = B z_t$,  $\\hat v_t = G z_t$\n\n$B$ : 500 × 64 (carte)\n$G$ : "
        "500 × 64\n\n$\\Psi, \\Phi$ : 1 000 variances", LEARNED)
    arrow(ax, (1.95, 4.2), (2.8, 4.2))
    arrow(ax, (4.6, 4.5), (5.2, 5.2))
    arrow(ax, (4.6, 3.9), (5.2, 3.2))
    arrow(ax, (7.2, 5.2), (7.75, 4.6))
    arrow(ax, (7.2, 3.2), (7.75, 3.8))
    arrow(ax, (9.45, 4.2), (10.35, 4.2))
    ax.text(8.6, 6.05, "$\\epsilon\\sim\\mathcal{N}(0,I)$", ha="center", fontsize=8)
    arrow(ax, (8.6, 5.9), (8.6, 4.95))
    box(ax, 6.2, 1.2, 4.3, 0.95, "KL$\\,[\\,q(z_t|x_t,v_t)\\;\\|\\;\\mathcal{N}(0,I)\\,]$", FIXED)
    box(ax, 11.5, 1.2, 2.3, 0.95, "$-\\log p(x_t,v_t|z_t)$", FIXED)
    arrow(ax, (6.2, 2.6), (6.2, 1.68))
    arrow(ax, (11.5, 2.9), (11.5, 1.68))
    ax.text(8.0, 0.35, "fonction de perte = − ELBO = somme des deux termes, sur 1 260 séances", fontsize=7.5,
            ha="center")
    legend(ax, 0.2, 6.7)
    fig.savefig("docs/pipeline/fig/vae.pdf", bbox_inches="tight")


def attention() -> None:
    """The network of cross-attention between stocks as it exists in src/risknet/model.py."""
    fig, ax = canvas(6.5, 6.4, 13, 12.8)
    box(ax, 2.2, 11.6, 3.4, 1.0, "22 descripteurs par titre\n(n × 22)", DATA)
    box(ax, 7.4, 11.6, 4.0, 1.0, "18 matrices de corrélation résiduelle\n+ 2 annexes (n × n × 20)", DATA)
    box(ax, 11.5, 11.6, 2.4, 1.0, "9 corrélations\nau marché (n × 9)", DATA)
    box(ax, 2.2, 9.7, 3.4, 1.0, "MLP 22 → 32 → 32\nembedding $h_i$", LEARNED)
    box(ax, 7.4, 9.7, 4.0, 1.0, "MLP 20 → 32 → 12\nbiais d'attention (3 × 4 têtes)", LEARNED)
    box(ax, 4.0, 7.6, 5.6, 1.2, "2 × bloc d'attention entre titres\n4 têtes, largeur 32, MLP 32 → 64 → 32", LEARNED)
    box(ax, 4.0, 5.6, 5.6, 1.1, "Voisinage : $A_h$ = softmax($q_hk_h'/\\sqrt{8}$ + biais)\n"
        "lissage $A_h\\,K_{5\\,ans}\\,A_h'$, $h=1..4$", LEARNED)
    box(ax, 5.2, 3.75, 8.0, 1.0, "$R$ = mélange convexe (softmax) : 18 matrices, 4 matrices lissées,\n"
        "ressemblance, « pas de lien »", LEARNED)
    box(ax, 5.2, 2.0, 8.0, 1.0, "Couche latente : 64 vecteurs propres de $R$, force de chacun apprise,\n"
        "+ fraction apprise du résidu", LEARNED)
    box(ax, 11.4, 7.6, 2.6, 1.2, "$\\beta_i$ : combinaison\napprise", LEARNED)
    box(ax, 11.4, 2.0, 2.6, 1.3, "$C=\\beta\\beta'+$\n$\\,D_\\beta R\\,D_\\beta$\ndiag = 1", RESULT)
    arrow(ax, (2.2, 11.1), (2.2, 10.2))
    arrow(ax, (7.4, 11.1), (7.4, 10.2))
    arrow(ax, (11.5, 11.1), (11.4, 8.2))
    arrow(ax, (2.2, 9.2), (2.9, 8.2))
    arrow(ax, (7.0, 9.2), (5.5, 8.2))
    arrow(ax, (4.0, 7.0), (4.0, 6.15))
    arrow(ax, (4.0, 5.05), (4.0, 4.25))
    ax.plot((9.2, 9.65, 9.65), (11.1, 10.6, 4.6), color="#333333", lw=0.8)
    arrow(ax, (9.65, 4.6), (9.2, 4.0))
    arrow(ax, (5.2, 3.25), (5.2, 2.5))
    arrow(ax, (9.2, 2.0), (10.1, 2.0))
    arrow(ax, (11.4, 7.0), (11.4, 2.65))
    arrow(ax, (6.8, 7.6), (10.1, 7.6))
    legend(ax, 2.0, 0.5)
    fig.savefig("docs/pipeline/fig/attention.pdf", bbox_inches="tight")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
    overview()
    vae()
    attention()
