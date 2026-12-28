"""Image preprocessing helpers."""


def flatten_image(images):
    return [[pixel for row in image for pixel in row] for image in images]
