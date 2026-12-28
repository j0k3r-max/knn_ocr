"""IDX binary format readers for the MNIST dataset."""


def bite_to_int(byte_data):
    return int.from_bytes(byte_data)


def get_idx_count(file_name):
    with open(file_name, "rb") as f:
        _ = f.read(4)  # magic number
        return bite_to_int(f.read(4))


def read_images(file_name, n_max_images=None):
    with open(file_name, "rb") as f:
        _ = f.read(4)  # magic number
        n_images = bite_to_int(f.read(4))
        n_rows = bite_to_int(f.read(4))
        n_cols = bite_to_int(f.read(4))
        images = []
        n_images_to_read = n_max_images if n_max_images is not None else n_images
        for _ in range(n_images_to_read):
            image = []
            for _ in range(n_rows):
                row = []
                for _ in range(n_cols):
                    pixel = bite_to_int(f.read(1))
                    row.append(pixel)
                image.append(row)
            images.append(image)
    return images


def read_labels(file_name, n_max_labels=None):
    with open(file_name, "rb") as f:
        _ = f.read(4)
        n_labels = bite_to_int(f.read(4))
        labels = []
        n_labels_to_read = n_max_labels if n_max_labels is not None else n_labels
        for _ in range(n_labels_to_read):
            label = bite_to_int(f.read(1))
            labels.append(label)
    return labels
