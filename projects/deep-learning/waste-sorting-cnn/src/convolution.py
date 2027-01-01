"""Convolution written as plain loops, to see what nn.Conv2d does."""
import numpy as np

# Positive on the right, negative on the left. The answer is large where the
# picture gets brighter from left to right, and near 0 where nothing changes.
VERTICAL_EDGES = np.array([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=np.float32)

# The same numbers turned by 90 degrees react to horizontal edges.
HORIZONTAL_EDGES = VERTICAL_EDGES.T


def convolve(image, kernel, stride=1, padding=0):
    """Slide the kernel over a 2D image. Multiply, add up, move on."""
    image = np.pad(image, padding)
    size = kernel.shape[0]
    rows = (image.shape[0] - size) // stride + 1
    columns = (image.shape[1] - size) // stride + 1
    feature_map = np.zeros((rows, columns), dtype=np.float32)
    for row in range(rows):
        for column in range(columns):
            top, left = row * stride, column * stride
            patch = image[top:top + size, left:left + size]
            feature_map[row, column] = (patch * kernel).sum()
    return feature_map


def relu(feature_map):
    """Keep positive numbers, turn negative numbers into 0."""
    return np.maximum(feature_map, 0)


def max_pool(feature_map, size=2):
    """Keep the largest number in every 2 x 2 square."""
    rows = feature_map.shape[0] // size
    columns = feature_map.shape[1] // size
    squares = feature_map[:rows * size, :columns * size]
    return squares.reshape(rows, size, columns, size).max(axis=(1, 3))
