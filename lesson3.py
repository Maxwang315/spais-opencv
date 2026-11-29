import cv2
import numpy as np

img = cv2.imread("garden.png")
if img is None:
    raise SystemExit("Couldn't load garden.png - run make_test_image.py first")

# --- Step 1: mask (Lesson 2) ---
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))

# --- Step 2: clean the mask (morphology) ---
# The kernel is the small square that slides over the mask. A 5x5 block of ones
# means "look at each pixel's 5x5 neighborhood". Bigger kernel = stronger effect.
kernel = np.ones((5, 5), np.uint8)

# MORPH_OPEN = erode then dilate. 
# Erode shrinks white areas so tiny specks vanish;
# dilate grows the surviving shapes back to roughly their original size.
clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
# MORPH_CLOSE = dilate then erode. Dilate fills small black holes inside shapes;
# erode shrinks the shapes back. Note we pass in `clean`, not `mask`, so the two
# steps are chained: first remove specks, then fill holes.
clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

# --- Step 3: find contours (outlines of each white blob) ---
# findContours traces the edge of every separate white region in the mask.
#   RETR_EXTERNAL: only outer outlines (ignore outlines of holes inside a blob).
#   CHAIN_APPROX_SIMPLE: store only the points needed (straight edges become
#                        just their endpoints), which saves memory.
# Returns two things: a list of contours (one per blob, each a list of (x, y)
# edge points) and a hierarchy describing nesting, which we don't use here.
contours, hierarchy = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# len() of the list = how many separate blobs were found.
print("blobs found:", len(contours))

# --- Step 4: measure each blob and draw results ---
# .copy() makes an independent copy of the image. Drawing functions modify the
# image you pass in, so we draw on the copy and keep the original untouched.
output = img.copy()

# Blobs smaller than this many pixels are treated as noise and skipped.
# Written in CAPS by convention to signal "a setting you might tune".
MIN_AREA = 200

# Counter for the blobs we actually keep (the ones big enough to be plants).
count = 0

# Loop over every contour; c is one blob's outline.
for c in contours:
    # Area enclosed by the outline, in pixels.
    area = cv2.contourArea(c)

    # `continue` skips the rest of this loop iteration and moves on to the next
    # contour, so anything too small never gets counted or drawn.
    if area < MIN_AREA:
        continue
    count += 1

    # Smallest upright rectangle around the blob: top-left corner (x, y),
    # width w and height h. Same (x, y, w, h) format that YOLO detectors output.
    x, y, w, h = cv2.boundingRect(c)

    # Moments are weighted sums over the shape, returned as a dictionary.
    #   M["m00"] = area
    #   M["m10"] = sum of all x positions, M["m01"] = sum of all y positions
    # Dividing gives the average x and y: the centroid (center of mass).
    # int() rounds down to whole pixels, since drawing functions need integers.
    M = cv2.moments(c)
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    # Draw the outline. drawContours expects a list of contours, hence [c].
    # -1 means "draw every contour in that list"; color is BGR cyan; 2 = line width.
    cv2.drawContours(output, [c], -1, (255, 255, 0), 2)

    # Draw the box. rectangle takes two corners (top-left and bottom-right),
    # not x/y/w/h, so the bottom-right corner is (x + w, y + h). Color is red.
    cv2.rectangle(output, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # Small filled white dot at the centroid (radius 4, thickness -1 = filled).
    cv2.circle(output, (cx, cy), 4, (255, 255, 255), -1)

    # Write a label like "#3" just above the box (y - 8 moves it up 8 pixels).
    # Arguments: image, text, bottom-left position of the text, font,
    # font scale (size), color, line thickness.
    cv2.putText(output, f"#{count}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # f-string: values inside {} are inserted into the text.
    # {area:.0f} formats the number with 0 decimal places.
    print(f"plant #{count}: center=({cx}, {cy})  area={area:.0f}  box=({x}, {y}, {w}, {h})")

print("plants counted:", count)

cv2.imshow("mask (raw)", mask)
cv2.imshow("mask (clean)", clean)
cv2.imshow("detections", output)
cv2.waitKey(0)
cv2.destroyAllWindows()
