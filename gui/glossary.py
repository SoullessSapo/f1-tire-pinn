"""What each physical parameter of the model means, in the interface's words.

One place for the names shown in the sidebar, the training charts and the
results table. The equations are those of tirepinn.physics:

    (E1)  dθ/dτ = A_gen·q·(1 + ζ·d) - (h₀ + h₁·v)·θ          temperature
    (E2)  dd/dτ = k_w·λ^m·exp(E_a·(θ + T) - κ·c)·(1 - d)      wear
          δ     = γ₁·d + γ₂·d^p                                pace loss [s]
"""

from __future__ import annotations

# name -> (symbol, short meaning, where it appears and what it does)
PARAMS: dict[str, tuple[str, str, str]] = {
    "zeta": ("ζ", "realimentación desgaste → temperatura",
             "(E1) factor (1 + ζ·d): con la banda más gastada, la misma fricción calienta más "
             "el neumático. Es la realimentación que produce el cliff."),
    "h0": ("h₀", "enfriamiento base",
           "(E1) cuánto calor pierde el neumático por sí solo, aunque el coche vaya despacio."),
    "h1": ("h₁", "enfriamiento por velocidad",
           "(E1) término h₁·v: cuánto más se enfría cuanto más rápido va el coche "
           "(convección forzada)."),
    "kw": ("k_w", "coeficiente de desgaste (Archard)",
           "(E2) ritmo base al que se consume la banda: escala todo el desgaste. "
           "Se estima con datos reales."),
    "m": ("m", "exponente de la carga",
          "(E2) λ^m: cuánto crece el desgaste con la carga mecánica en g "
          "(curvas rápidas, frenadas fuertes)."),
    "Ea": ("Eₐ", "activación térmica (Arrhenius)",
           "(E2) exp(E_a·(θ + T)): cuánto se acelera el desgaste cuando sube la temperatura "
           "del neumático y de la pista."),
    "kappa": ("κ", "resistencia del compuesto",
              "(E2) exp(-κ·c), con c = 0 blando y 1 duro: cuánto menos se gasta un compuesto "
              "duro. El signo lo deciden los datos. Se estima con datos reales."),
    "gamma1": ("γ₁", "pérdida de ritmo lineal [s]",
               "(δ) segundos por vuelta que cuesta el desgaste gradual: δ crece γ₁ por cada "
               "unidad de d. No identificable con tiempos de vuelta: mejor dejarlo fijo."),
    "gamma2": ("γ₂", "pérdida de ritmo del cliff [s]",
               "(δ) segundos extra cuando la banda se acaba (d → 1, término γ₂·d^p). "
               "No identificable con tiempos de vuelta: mejor dejarlo fijo."),
    "A_gen": ("A_gen", "generación de calor por fricción",
              "(E1) cuánto calienta la energía de fricción q. Fijo: ancla la escala de "
              "temperatura."),
    "p": ("p", "exponente del cliff",
          "(δ) lo brusco que es el cliff: con p grande, γ₂·d^p es casi 0 hasta que d se "
          "acerca a 1. Fijo."),
}


def label(name: str) -> str:
    """'kw' -> 'k_w · coeficiente de desgaste (Archard)'."""
    symbol, short, _ = PARAMS.get(name, (name, "", ""))
    return f"{symbol} · {short}" if short else name


def short(name: str) -> str:
    return PARAMS.get(name, (name, "", ""))[1]


def detail(name: str) -> str:
    return PARAMS.get(name, (name, "", ""))[2]


def help_text(names) -> str:
    """Markdown list of the given parameters, for a widget's help tooltip."""
    return "\n\n".join(f"**{PARAMS[n][0]}** ({n}): {PARAMS[n][2]}" for n in names if n in PARAMS)


EQUATIONS = (
    "**(E1) temperatura:** dθ/dτ = A_gen·q·(1 + ζ·d) - (h₀ + h₁·v)·θ  \n"
    "**(E2) desgaste:** dd/dτ = k_w·λ^m·exp(E_a·(θ + T) - κ·c)·(1 - d)  \n"
    "**Ritmo observado:** δ = γ₁·d + γ₂·d^p  \n"
    "θ temperatura del neumático, d desgaste (0 nuevo, 1 acabado), q energía de fricción, "
    "λ carga en g, v velocidad, T temperatura de pista, c compuesto (0 blando, 1 duro)."
)
