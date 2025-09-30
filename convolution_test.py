from PIL import Image
import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt

# Load the images as grayscale (values in range [0, 255])
img1 = Image.open("uma.jpg").convert("L")
img2 = Image.open("output_convolved_noised.png").convert("L")

# Convert to NumPy arrays
arr1 = np.array(img1, dtype=np.float32)
arr2 = np.array(img2, dtype=np.uint8)

# Define the convolution kernel
kernel = (1/8) * np.array([[1, 1, 0],
                           [1, 2, 1],
                           [0, 1, 1]], dtype=np.float32)

# Apply convolution (use 'same' to keep original size, boundary fill with 0)
filtered = convolve2d(arr1, kernel, mode="same", boundary="fill", fillvalue=0)

# Round and clip to [0, 255], then cast to uint8 (C++ static_cast<unsigned char>)
filtered_uint8 = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)

# Compare with the second image
if filtered_uint8.shape != arr2.shape:
    print("Images have different dimensions, so they cannot be equal.")
else:
    diff = np.abs(filtered_uint8.astype(np.int16) - arr2.astype(np.int16))
    differing_pixels = np.argwhere(diff > 2)

    if differing_pixels.size == 0:
        print("The images are equal (differences <= 1 everywhere).")
    else:
        first_diff = tuple(differing_pixels[0])  # (row, col)
        total_diff = differing_pixels.shape[0]

        print("The images are NOT equal (found differences > 1).")
        print(f"First differing pixel at {first_diff}, "
              f"filtered={filtered_uint8[first_diff]}, img2={arr2[first_diff]}")
        print(f"Total differing pixels: {total_diff}")
