
function getRotatedSize(width, height, rotation) {
  const radians = (rotation * Math.PI) / 180;

  return {
    width:
      Math.abs(Math.cos(radians) * width) +
      Math.abs(Math.sin(radians) * height),
    height:
      Math.abs(Math.sin(radians) * width) +
      Math.abs(Math.cos(radians) * height)
  };
}

export function getCroppedImage(imageSrc, pixelCrop, rotation = 0) {
  return new Promise((resolve, reject) => {
    const image = new Image();

    image.onload = () => {
      try {
        if (
          !pixelCrop ||
          pixelCrop.width <= 0 ||
          pixelCrop.height <= 0
        ) {
          throw new Error("Invalid crop dimensions.");
        }

        const rotatedSize = getRotatedSize(
          image.naturalWidth,
          image.naturalHeight,
          rotation
        );

        const rotatedCanvas = document.createElement("canvas");
        rotatedCanvas.width = Math.ceil(rotatedSize.width);
        rotatedCanvas.height = Math.ceil(rotatedSize.height);

        const rotatedContext = rotatedCanvas.getContext("2d");

        if (!rotatedContext) {
          throw new Error("Could not create rotation canvas.");
        }

        rotatedContext.translate(
          rotatedCanvas.width / 2,
          rotatedCanvas.height / 2
        );

        rotatedContext.rotate((rotation * Math.PI) / 180);

        rotatedContext.drawImage(
          image,
          -image.naturalWidth / 2,
          -image.naturalHeight / 2
        );

        const x = Math.max(0, pixelCrop.x);
        const y = Math.max(0, pixelCrop.y);

        const width = Math.min(
          pixelCrop.width,
          rotatedCanvas.width - x
        );

        const height = Math.min(
          pixelCrop.height,
          rotatedCanvas.height - y
        );

        if (width <= 0 || height <= 0) {
          throw new Error("Crop area is outside the image.");
        }

        const croppedCanvas = document.createElement("canvas");
        croppedCanvas.width = Math.round(width);
        croppedCanvas.height = Math.round(height);

        const croppedContext = croppedCanvas.getContext("2d");

        if (!croppedContext) {
          throw new Error("Could not create crop canvas.");
        }

        croppedContext.drawImage(
          rotatedCanvas,
          x,
          y,
          width,
          height,
          0,
          0,
          croppedCanvas.width,
          croppedCanvas.height
        );

        croppedCanvas.toBlob(
          (blob) => {
            if (!blob) {
              reject(new Error("Could not create cropped image."));
              return;
            }

            resolve(blob);
          },
          "image/jpeg",
          0.95
        );
      } catch (error) {
        reject(error);
      }
    };

    image.onerror = () => {
      reject(new Error("Could not load image for cropping."));
    };

    image.src = imageSrc;
  });
}

export async function correctImageOrientation(file, rotationInfo) {
  // No EXIF transformation is required.
  if (!rotationInfo || rotationInfo.canvas !== true) {
    return file;
  }

  const imageUrl = URL.createObjectURL(file);

  try {
    const image = await new Promise((resolve, reject) => {
      const img = new Image();

      img.onload = () => resolve(img);
      img.onerror = () =>
        reject(new Error("Could not load image for orientation correction."));

      img.src = imageUrl;
    });

    const width = image.naturalWidth;
    const height = image.naturalHeight;

    const radians = Number.isFinite(rotationInfo.rad)
      ? rotationInfo.rad
      : ((rotationInfo.deg || 0) * Math.PI) / 180;

    const rotatedSize = getRotatedSize(
      width,
      height,
      (radians * 180) / Math.PI
    );

    const canvas = document.createElement("canvas");

    canvas.width = Math.ceil(rotatedSize.width);
    canvas.height = Math.ceil(rotatedSize.height);

    const ctx = canvas.getContext("2d");

    if (!ctx) {
      throw new Error("Could not create image canvas.");
    }

    ctx.translate(canvas.width / 2, canvas.height / 2);
    ctx.rotate(radians);

    ctx.scale(
      rotationInfo.scaleX ?? 1,
      rotationInfo.scaleY ?? 1
    );

    ctx.drawImage(
      image,
      -width / 2,
      -height / 2,
      width,
      height
    );

    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob(
        (result) => {
          if (result) {
            resolve(result);
          } else {
            reject(new Error("Could not correct image orientation."));
          }
        },
        "image/jpeg",
        0.95
      );
    });

    return new File(
      [blob],
      "dermai-oriented-image.jpg",
      { type: "image/jpeg" }
    );
  } finally {
    URL.revokeObjectURL(imageUrl);
  }
}
