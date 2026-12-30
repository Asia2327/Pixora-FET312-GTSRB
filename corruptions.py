import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def corrupt(img, kind, severity, image_index=0):
    """Görüntüye belirtilen corruption türünü uygula."""

    if severity not in [1, 2, 3]:
        raise ValueError("Severity 1, 2 veya 3 olmalıdır.")

    image = img.convert("RGB").resize((64, 64))

    if kind == "brightness":
        factors = [0.7, 0.5, 0.3]
        image = ImageEnhance.Brightness(image).enhance(
            factors[severity - 1]
        )

    elif kind == "blur":
        radii = [1.0, 2.0, 3.0]
        image = image.filter(
            ImageFilter.GaussianBlur(radius=radii[severity - 1])
        )

    elif kind == "noise":
        levels = [0.05, 0.10, 0.15]
        rng = np.random.default_rng(
            image_index + severity * 100000
        )

        arr = np.asarray(image).astype(np.float32) / 255.0
        noise = rng.normal(0, levels[severity - 1], arr.shape)
        arr = np.clip(arr + noise, 0, 1)

        image = Image.fromarray((arr * 255).astype(np.uint8))

    elif kind == "low_resolution":
        sizes = [32, 16, 8]
        small = image.resize(
            (sizes[severity - 1], sizes[severity - 1]),
            Image.Resampling.BILINEAR
        )
        image = small.resize((64, 64), Image.Resampling.BILINEAR)

    else:
        raise ValueError("Geçersiz corruption türü: " + str(kind))

    return image
