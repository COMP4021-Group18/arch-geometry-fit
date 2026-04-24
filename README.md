# Arch-trace tools (HKUST archway → game mushroom geometry)

## What this is
CV pipeline that traced the **real HKUST LG4-Piazza archway** from a photograph
and fit an ellipse-cap + rect-stem model to it. The fit became the new
`MUSHROOM` geometry in the UST-Pong game (replacing the eyeballed "fake mushroom"
that didn't resonate with HKUST students).

## Files
| | purpose |
|--|--|
| `target.jpg` | The photo used as ground truth |
| `mask.py` | Generates the "sky visible through arch" binary mask via HSV thresholds |
| `sky-mask.png` | Output of mask.py — solid dome + rect-stem shape |
| `optimize_fit.py` | Fits 7-param mushroom (cx, rx, ry, cy, capY1, stem_half, stemY1) via Nelder-Mead on Gaussian-smoothed squared XOR loss |
| `final-fit-on-mask.png` | Visual: orange = fit, red/blue = fit-only/mask-only |
| `final-fit-on-photo.png` | Final fit overlaid on original photo |

## Final fit (image px)
- Full ellipse: cx=540, cy=1220, rx=504, ry=461 (ry/rx=0.916, nearly circular)
- Cap peak y=759, cap spring y=1090, visible cap height 332
- Cap = top **35.9%** of the full ellipse (cut **above** centre by 130 px)
- Stem: x=[184, 895] (half-width 356), y1=1197
- Step-top ledges: 128 px each side

Loss dropped 80.6% from upper-half-ellipse initial.

## To re-run
```bash
# one-time setup
python3 -m venv venv
source venv/bin/activate
pip install opencv-python-headless numpy scipy pillow

# build mask then optimize
python3 mask.py
python3 optimize_fit.py
```

## Why top-fraction instead of upper-half
The real arch's cap is visually less than half of the full ellipse —
the walls are tangent to the ellipse at a point ABOVE its widest cross-section,
so the arch "flares" slightly at the cap base (step-top ledges).
The current game model (cap = upper half ellipse, stem = narrower rect) can't
express that without an extra param for the full-ellipse centre separate from
the cap spring line.
