import cv2
import numpy as np
import skimage as ski

IMAGE_PATH = "U2OS.tif"
THRESHOLD_SENSITIVITY = 0.2 # between 0 and 1, determines how small of a speck should be ignored in processing relative to the largest nucleus size
MIN_PEAK_DISTANCE = 15
MIN_PEAK_INTENSITY = 0.1

def prepare_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
    if image is None:
        raise ValueError("Could not read image")
    image = cv2.GaussianBlur(image, (3, 3), 0)
    normalized = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    normalized = cv2.morphologyEx(normalized, cv2.MORPH_CLOSE, kernel)
    # fills holes

    low, high = np.percentile(normalized, [1, 99])
    thresholded = cv2.threshold(normalized, low + (high - low) * 0.25, 255, cv2.THRESH_OTSU)[1]
    # this helps deal with images that are filled with nuclei or almost barren.

    return thresholded

def dot_peaks(coordinates, image):
    image = image.copy()
    image = image.astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    i = 0
    for (row, col) in coordinates:
        i += 1
        cv2.putText(
            img=image,
            text=str(i),
            org=(col - 8, row + 8),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.6,
            color=(50,255,50),
            thickness=2,
            lineType=cv2.LINE_AA
        )

    return image, i


def count_nuclei(image):
    distancetf = cv2.distanceTransform(image, cv2.DIST_L2, 3)
    heatmap = cv2.normalize(distancetf, distancetf, 0, 255, cv2.NORM_MINMAX)
    low, high = np.percentile(heatmap, [1, 99])
    th_heatmap = cv2.threshold(heatmap, high * THRESHOLD_SENSITIVITY, 255, cv2.THRESH_TOZERO)[1]
    # gets rid of all specks that aren't at least (threshold_sensitivity)% as large as the largest nucleus

    peaks = ski.feature.peak_local_max(
        th_heatmap,
        min_distance=MIN_PEAK_DISTANCE,
        threshold_rel=MIN_PEAK_INTENSITY,
        exclude_border = False
    )

    numbered, numPeaks = dot_peaks(peaks, th_heatmap)
    return numbered, numPeaks



image = prepare_image(IMAGE_PATH)
numbered_img, count = count_nuclei(image)
cv2.imwrite("output_peaks.png", numbered_img)
cv2.imshow(IMAGE_PATH + " - prepared", image)
cv2.imshow(IMAGE_PATH +  " - " + str(count) + " nuclei detected", numbered_img)
cv2.waitKey(0)
cv2.destroyAllWindows()