import cv2
import numpy as np

# Create a random number generator. The 0 is the "seed": the same seed gives the
# same "random" numbers every run, so everyone gets an identical test image.
rng = np.random.default_rng(0)

# np.full(shape, fill_value, dtype): like np.zeros from Lesson 1, but every pixel
# starts as the given value instead of 0. Here: a 400x600 image filled with
# BGR (40, 70, 110), a brown "soil" color.
img = np.full((400, 600, 3), (40, 70, 110), np.uint8)

# Loop over a list of tuples. Each tuple is unpacked into x, y, r
# (center x, center y, radius) for one "plant".
for (x, y, r) in [(90, 100, 45), (250, 90, 35), (430, 120, 55), (150, 290, 40), (380, 300, 30), (520, 300, 25)]:
    # cv2.circle(image, center, radius, color, thickness) draws a circle in place.
    # Center is given as (x, y), i.e. column first, unlike array indexing [y, x].
    # A thickness of -1 means "filled" instead of just an outline.
    cv2.circle(img, (x, y), r, (50, 170, 60), -1)

# img.shape[:2] is (height, width), dropping the channel count.
# rng.random(...) makes an array of that shape filled with random numbers in [0, 1).
# "< 0.004" turns it into a True/False array: about 0.4% of pixels are True.
noise = rng.random(img.shape[:2]) < 0.004

# Boolean indexing: every pixel where noise is True gets set to green.
# This scatters tiny green specks over the image to imitate real-world noise.
img[noise] = (50, 170, 60)

cv2.imwrite("garden.png", img)
print("wrote garden.png")


