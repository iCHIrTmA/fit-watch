"""How a watch will wear on a wrist: plain arithmetic on the spec and the wrist measurements, no model calls."""
from wrist_pose import AVERAGE, FLAT_RATIO


def assess(spec, circumference_mm=None, flat_mm=None):
    """Returns {"headline", "points", "numbers"}; every sentence can be shown to the visitor."""
    flat = flat_mm or FLAT_RATIO * (circumference_mm or AVERAGE)
    measured = "flat width" if flat_mm else "circumference" if circumference_mm else None
    d, l2l, thick, lug = (spec[k] for k in ("case_diameter_mm", "lug_to_lug_mm", "thickness_mm", "lug_width_mm"))
    ratio = l2l / flat
    est = spec.get("estimated_fields", [])

    if ratio > 1:
        headline, span = "Too long for this wrist", f"The lugs reach about {(l2l - flat) / 2:.0f} mm past the flat of your wrist on each side."
    elif ratio > .92:
        headline, span = "Fits, but only just", "The lugs run almost edge to edge, so it will wear large."
    elif ratio > .78:
        headline, span = "A good fit", "The lugs stay inside the flat of your wrist with a little room on each side."
    elif ratio > .66:
        headline, span = "A comfortable, compact fit", "There is clear wrist on both sides of the lugs."
    else:
        headline, span = "Wears small on this wrist", "It covers well under two thirds of your wrist."
    points = [f"Lug to lug is {l2l:g} mm on a flat wrist width of about {flat:.0f} mm ({100 * ratio:.0f}%). {span}"]

    if thick <= 10:
        cuff = "It slips under a shirt cuff easily."
    elif thick <= 12.5:
        cuff = "It goes under most shirt cuffs, but a tight cuff may catch."
    elif thick <= 14.5:
        cuff = "Expect a fitted shirt cuff to catch on it."
    else:
        cuff = "It will usually sit outside a shirt cuff."
    points.append(f"It is {thick:g} mm thick. {cuff}")
    share = lug / d
    points.append(f"The {lug:g} mm strap on a {d:g} mm case looks " +
                  ("wide and sturdy." if share > .53 else "slim against the case." if share < .47 else "balanced."))
    if not measured:
        points.append(f"You gave no wrist size, so this uses an average man's wrist, {AVERAGE / 25.4:.0f} inches ({AVERAGE / 10:.1f} cm) around. Add yours for a real answer.")
    named = {"case_diameter_mm": "case diameter", "lug_to_lug_mm": "lug to lug", "thickness_mm": "thickness", "lug_width_mm": "strap width"}
    guessed = [named[e] for e in est if e in named]
    if guessed:
        points.append(f"Not published, so estimated: {', '.join(guessed)}.")
    return {"headline": headline, "points": points,
            "numbers": {"flat_wrist_mm": round(flat, 1), "lug_to_lug_share": round(ratio, 2), "wrist_source": measured or "average"}}
