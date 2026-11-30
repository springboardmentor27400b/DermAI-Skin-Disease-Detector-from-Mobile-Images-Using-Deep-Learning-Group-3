# DermAI image preprocessing notes

The authenticated upload API preserves an untouched original and stores a separate processed PNG, normalized NumPy tensor, and per-image preprocessing metadata. Decoded images receive EXIF orientation correction once. Grayscale and palette images are converted to RGB; transparency is composited onto white.

The classifier transform uses a direct bilinear resize to the configured square input size, followed by ImageNet channel normalization. Bilinear matches the training transform. This may distort aspect ratio. The optional `bbox` argument is accepted for API compatibility but is not used to crop the image. The classical region proposal remains quality guidance only.

The checked-in sample inputs are synthetic engineering fixtures, not medical images. They exercise RGB, grayscale, RGBA, and corrupt-image handling. These fixtures do not validate diagnostic accuracy or clinical image quality. Quality thresholds are provisional and require evaluation on representative capture devices and conditions.
