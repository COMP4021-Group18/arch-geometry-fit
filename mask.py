#!/usr/bin/env python3
"""Build a cleaner mask of the SKY/VIEW visible through the arch cutout.

Strategy: target the characteristic features of the scene behind the arch
(blue sky, white clouds, distant-mountain greens/blue-greens) while
rejecting the gray tiled wall and the gray plaza.

Saves:
  debug-sky.png  — the sky mask alone
  debug-wall.png — wall mask (reference)
  overlay-sky.png — mask tinted over the original for eyeballing
"""
import cv2
import numpy as np

SRC = "/Users/evnchn/Downloads/IMAGE_TRACE_TARGET.jpg"
img = cv2.imread(SRC)
H, W = img.shape[:2]

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)

# 1) BLUE SKY — cyan/blue hue with some saturation, bright
#    OpenCV H scale: 0..180; blue ~= 100..130; cyan ~= 80..100
blue_sky = ((h >= 80) & (h <= 135) & (s >= 25) & (v >= 100)).astype(np.uint8) * 255

# 2) WHITE CLOUDS / BRIGHT HAZE — very bright, any saturation
white_cloud = (v >= 215).astype(np.uint8) * 255

# 3) DISTANT HILLS (green-blue, faded) — the hills behind the arch
#    Bluish-green with moderate S + moderate V
hills = ((h >= 50) & (h <= 100) & (s >= 20) & (s <= 120) & (v >= 90) & (v <= 200)).astype(np.uint8) * 255

sky_mask = blue_sky | white_cloud | hills

# Exclude the wall: gray (S < 30) + mid-V. In particular kill anything with saturation
# < 15 AND very uniform brightness (wall signature).
wall = ((s < 35) & (v > 60) & (v < 220)).astype(np.uint8) * 255
sky_mask = cv2.bitwise_and(sky_mask, cv2.bitwise_not(wall))

# Exclude sky above the wall and plaza below the arch floor.
# Arch opening sits roughly at y=640..1220 in the image.
sky_mask[:640, :] = 0
sky_mask[1220:, :] = 0

# Morphology: close small gaps (tile grout shows through sky edges), remove noise
k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_CLOSE, k_close)
k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_OPEN, k_open)

# Largest connected blob should be the sky seen through the arch
num, labels, stats, _ = cv2.connectedComponentsWithStats(sky_mask, connectivity=8)
areas = [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, num)]
areas.sort(key=lambda t: -t[1])
print(f"Top 5 sky blobs:")
for i, a in areas[:5]:
    x, y, w, hh, ar = stats[i, :5]
    print(f"  label={i}  bbox=({x},{y},{w},{hh})  area={ar}")

if areas:
    main_label = areas[0][0]
    main_mask = (labels == main_label).astype(np.uint8) * 255
    cv2.imwrite("/tmp/arch-trace/debug-sky-main.png", main_mask)

cv2.imwrite("/tmp/arch-trace/debug-sky.png", sky_mask)
cv2.imwrite("/tmp/arch-trace/debug-wall.png", wall)

# Tint main sky blob over the original photo for user review
tint = np.zeros_like(img)
if areas:
    tint[main_mask > 0] = (0, 255, 255)  # yellow
overlay = cv2.addWeighted(img, 0.7, tint, 0.45, 0)
cv2.imwrite("/tmp/arch-trace/overlay-sky.png", overlay)
print("Saved debug-sky.png, debug-sky-main.png, overlay-sky.png")
