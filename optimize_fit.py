#!/usr/bin/env python3
"""Fit mushroom (top-portion ellipse cap + independent rect stem) to sky mask.

Model: 7 params
  cx, rx, ry, cy        — full ellipse (centre + radii)
  capY1                 — where cap cuts (anywhere from peak down; can be above
                          or below ellipse centre, giving top-X% of ellipse)
  stem_half             — stem half-width (INDEPENDENT of cap cut width)
  stemY1                — stem bottom

Cap peak = cy - ry.
Cap is the top portion of ellipse from peak down to capY1.
Step-top ledges at y=capY1 join cap edges to stem edges when they differ.

Loss: Gaussian-smoothed squared XOR (penalises large contiguous errors).
"""
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter

MASK = "/tmp/arch-trace/debug-sky-main.png"
mask = cv2.imread(MASK, cv2.IMREAD_GRAYSCALE)
H, W = mask.shape
mask_bin = (mask > 0).astype(np.float32)

def render(params):
    cx, rx, ry, cy, capY1, stem_half, stemY1 = params
    if rx <= 0 or ry <= 0 or stem_half <= 0:
        return None
    capY0 = cy - ry  # peak of full ellipse
    if not (0 <= capY0 < capY1 < stemY1 < H):
        return None
    stemX0 = cx - stem_half
    stemX1 = cx + stem_half
    if not (0 <= stemX0 < stemX1 < W):
        return None
    img = np.zeros_like(mask, dtype=np.uint8)
    # Full ellipse filled
    cv2.ellipse(img, (int(round(cx)), int(round(cy))), (int(round(rx)), int(round(ry))),
                0, 0, 360, 255, -1)
    # Cut off everything below capY1 (keeping top portion of ellipse)
    img[int(round(capY1)) + 1:, :] = 0
    # Add stem rectangle
    cv2.rectangle(img,
                  (int(round(stemX0)), int(round(capY1))),
                  (int(round(stemX1)), int(round(stemY1))),
                  255, -1)
    return img

# Loss: Gaussian-smoothed squared XOR so big blobs weigh more than scattered noise.
GAUSSIAN_SIGMA = 25

def loss(params):
    r = render(params)
    if r is None:
        return 1e10
    fit = (r > 0).astype(np.float32)
    xor = np.abs(fit - mask_bin)  # 0 or 1
    smooth = gaussian_filter(xor, sigma=GAUSSIAN_SIGMA)
    return float((smooth ** 2).sum())

# Initial guess: cap is upper half of short-wide ellipse, stem narrower
# cx=540, rx=450, ry=330, cy=1090 (upper-half means capY1=cy=1090).
# stem_half=365, stemY1=1200
init = np.array([540.0, 450.0, 330.0, 1090.0, 1090.0, 365.0, 1200.0])
l0 = loss(init)
print(f"Initial weighted-XOR loss: {l0:.1f}")

# First pass: Nelder-Mead from upper-half initial
res = minimize(loss, init, method="Nelder-Mead",
               options=dict(maxiter=5000, xatol=0.3, fatol=0.05, disp=True))
best = res.x.copy()
best_loss = res.fun

# Second pass: try a different initial with cut ABOVE centre (cap < 50% ellipse)
init2 = np.array([540.0, 450.0, 500.0, 1200.0, 1100.0, 365.0, 1200.0])  # cap is top 20% of tall ellipse
try:
    res2 = minimize(loss, init2, method="Nelder-Mead",
                    options=dict(maxiter=5000, xatol=0.3, fatol=0.05, disp=False))
    if res2.fun < best_loss:
        best = res2.x.copy()
        best_loss = res2.fun
        print(f"Cut-above-centre init was better: {res2.fun:.1f}")
except Exception as e:
    print(f"Second pass failed: {e}")

final = best
print(f"\nFinal loss: {best_loss:.1f}  reduction: {100*(1-best_loss/l0):.1f}%")
cx, rx, ry, cy, capY1, stem_half, stemY1 = final
capY0 = cy - ry
cut_dy = capY1 - cy  # positive = cut below centre; negative = cut above centre
cut_frac = cut_dy / ry
# Fraction of ellipse EXPOSED as cap: from peak (y = cy-ry) to capY1.
# That's (capY1 - (cy - ry)) / (2*ry) of the full ellipse height.
exposed_frac = (capY1 - (cy - ry)) / (2 * ry)
print(f"\nFit params:")
print(f"  cx={cx:.0f}  cy={cy:.0f}  rx={rx:.0f}  ry={ry:.0f}  ry/rx={ry/rx:.3f}")
print(f"  cap: peak y={capY0:.0f}  spring y={capY1:.0f}  visible height={capY1-capY0:.0f}")
print(f"  cut_dy={cut_dy:.0f}  cut_frac={cut_frac:.3f}  (negative = cut above centre)")
print(f"  cap exposed = top {exposed_frac*100:.1f}% of full ellipse")
print(f"  stem: half-width={stem_half:.0f}  x=[{cx-stem_half:.0f}..{cx+stem_half:.0f}]  y1={stemY1:.0f}")

# Sanity check: cap x-range at cut
if abs(cut_frac) < 0.999:
    cap_cut_half = rx * np.sqrt(1 - cut_frac ** 2)
    print(f"  cap half-width at spring = {cap_cut_half:.0f}  (vs stem {stem_half:.0f})")
    if cap_cut_half > stem_half:
        print(f"  → step-top ledges: {cap_cut_half - stem_half:.0f} px each side")

# Visualise
vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
fit_img = render(final)
# Show where fit disagrees with mask (red = fit only, blue = mask only)
fit_bin = (fit_img > 0)
mask_bool = (mask > 0)
vis[(fit_bin) & (~mask_bool)] = (0, 0, 255)      # fit overshoots (red)
vis[(~fit_bin) & (mask_bool)] = (255, 0, 0)      # fit undershoots (blue)

# Draw fit outline on top
cxi, cyi, rxi, ryi = int(round(cx)), int(round(cy)), int(round(rx)), int(round(ry))
capY0i, capY1i, stemY1i = int(round(capY0)), int(round(capY1)), int(round(stemY1))
stemX0i = int(round(cx - stem_half))
stemX1i = int(round(cx + stem_half))
# Cap arc: sample ellipse points where y <= capY1i
pts = []
for t_deg in np.linspace(0, 360, 720):
    t = np.radians(t_deg)
    x = cxi + rxi * np.cos(t)
    y = cyi + ryi * np.sin(t)
    if y <= capY1i:
        pts.append((int(round(x)), int(round(y))))
if pts:
    poly = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [poly], False, (0, 200, 255), 3)
# Step-top ledges + stem walls + floor
cv2.line(vis, (stemX0i, capY1i), (stemX0i, stemY1i), (0, 200, 255), 3)
cv2.line(vis, (stemX1i, capY1i), (stemX1i, stemY1i), (0, 200, 255), 3)
cv2.line(vis, (stemX0i, stemY1i), (stemX1i, stemY1i), (0, 200, 255), 3)
# Where cap edge meets stem edge: step ledges
if abs(cut_frac) < 0.999:
    cap_cut_half = rx * np.sqrt(1 - cut_frac ** 2)
    cap_lx = int(round(cx - cap_cut_half))
    cap_rx = int(round(cx + cap_cut_half))
    if cap_lx < stemX0i:
        cv2.line(vis, (cap_lx, capY1i), (stemX0i, capY1i), (0, 200, 255), 3)
    if cap_rx > stemX1i:
        cv2.line(vis, (cap_rx, capY1i), (stemX1i, capY1i), (0, 200, 255), 3)

cv2.imwrite("/tmp/arch-trace/fit-on-mask.png", vis)

# Overlay on original photo
SRC = "/Users/evnchn/Downloads/IMAGE_TRACE_TARGET.jpg"
orig = cv2.imread(SRC)
tint = np.zeros_like(orig); tint[mask > 0] = (0, 255, 255)
overlay = cv2.addWeighted(orig, 0.7, tint, 0.35, 0)
if pts:
    cv2.polylines(overlay, [poly], False, (0, 200, 255), 3)
cv2.line(overlay, (stemX0i, capY1i), (stemX0i, stemY1i), (0, 200, 255), 3)
cv2.line(overlay, (stemX1i, capY1i), (stemX1i, stemY1i), (0, 200, 255), 3)
cv2.line(overlay, (stemX0i, stemY1i), (stemX1i, stemY1i), (0, 200, 255), 3)
if abs(cut_frac) < 0.999:
    if cap_lx < stemX0i:
        cv2.line(overlay, (cap_lx, capY1i), (stemX0i, capY1i), (0, 200, 255), 3)
    if cap_rx > stemX1i:
        cv2.line(overlay, (cap_rx, capY1i), (stemX1i, capY1i), (0, 200, 255), 3)
cv2.imwrite("/tmp/arch-trace/detected.png", overlay)
print("Saved fit-on-mask.png (RED = fit-extra, BLUE = mask-extra) + detected.png")
