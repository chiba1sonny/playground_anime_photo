import argparse
import cv2
import numpy as np


def stylize(image, colors=8):
    pixels = image.reshape(-1, 3).astype(np.float32)
    if not 1 <= colors <= len(pixels):
        raise ValueError("Color count must be between 1 and the pixel count")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 7), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, 7, 7
    )
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
    _, labels, centers = cv2.kmeans(
        pixels, colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )
    reduced = centers.astype(np.uint8)[labels.ravel()].reshape(image.shape)
    blurred = cv2.bilateralFilter(reduced, 10, 250, 250)
    return cv2.bitwise_and(blurred, blurred, mask=edges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--colors", type=int, default=8)
    args = parser.parse_args()
    image = cv2.imread(args.input)
    if image is None:
        parser.error("Cannot read input image")
    cv2.setRNGSeed(0)
    if not cv2.imwrite(args.output, stylize(image, args.colors)):
        parser.error("Cannot write output image")
