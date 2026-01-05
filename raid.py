from PIL import Image, ImageDraw
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
import os
from scipy.ndimage import gaussian_filter

# List of images to process
image_paths = ["object.png", "raid.jpg","hlo.jpg"]

# Parameters
min_area = 500

for image_path in image_paths:
    if not os.path.exists(image_path):
        print(f"Image '{image_path}' not found!")
        continue

    print(f"\nProcessing image: {image_path}")

    # Load and preprocess
    img = Image.open(image_path).convert("L")
    img_array = np.array(img)
    blurred = gaussian_filter(img_array, sigma=2)

    # Thresholding
    threshold = blurred.mean()
    binary_img = blurred < threshold

    binary_img = ndimage.binary_opening(binary_img, structure=np.ones((5, 5)))
    binary_img = ndimage.binary_closing(binary_img, structure=np.ones((5, 5)))

    # Label connected components
    labeled_array, num_features = ndimage.label(binary_img)

    # Filter objects by area
    object_areas = ndimage.sum(binary_img, labeled_array, range(1, num_features + 1))
    valid_labels = [i+1 for i, area in enumerate(object_areas) if area > min_area]
    final_mask = np.isin(labeled_array, valid_labels)
    final_labeled_array, final_count = ndimage.label(final_mask)

    print(f"Final number of objects detected in {image_path}: {final_count}")

    # Draw bounding boxes
    slices = ndimage.find_objects(final_labeled_array)
    img_with_boxes = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img_with_boxes)

    for i, s in enumerate(slices):
        if s:
            y1, y2 = s[0].start, s[0].stop
            x1, x2 = s[1].start, s[1].stop
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            draw.text((x1, y1 - 10), f"{i+1}", fill="yellow")

    # Display results
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(binary_img, cmap='gray')
    plt.title(f"{image_path} - Binary Image (Cleaned)")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(img_with_boxes)
    plt.title(f"{image_path} - Detected Objects: {final_count}")
    plt.axis('off')

    plt.tight_layout()
    plt.show()
