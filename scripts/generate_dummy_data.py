import os
import json
import numpy as np
import cv2
import random

def generate_data(root_dir, num_samples=50):
    os.makedirs(root_dir, exist_ok=True)

    for i in range(num_samples):
        # Generate random image
        img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

        # Draw some lines to simulate parking slots
        for _ in range(5):
            pt1 = (random.randint(0, 512), random.randint(0, 512))
            pt2 = (random.randint(0, 512), random.randint(0, 512))
            cv2.line(img, pt1, pt2, (255, 255, 255), 2)

        cv2.imwrite(os.path.join(root_dir, f"sample_{i}.jpg"), img)

        # Generate random annotations
        marks = []
        for _ in range(random.randint(1, 10)):
            # x, y, dir_x, dir_y, shape
            # shape corresponds to channel 5 in the target tensor.
            # In notebook it was used to classify point type.
            mark = [
                random.uniform(0, 512),
                random.uniform(0, 512),
                random.uniform(-1, 1),
                random.uniform(-1, 1),
                random.choice([0.0, 1.0]) # Shape class
            ]
            marks.append(mark)

        slots = []
        for _ in range(random.randint(0, 5)):
            slot = [
                random.uniform(0, 512),
                random.uniform(0, 512),
                random.uniform(0, 512),
                random.uniform(0, 512),
                random.randint(1, 2) # Type
            ]
            slots.append(slot)

        data = {"marks": marks, "slots": slots}

        with open(os.path.join(root_dir, f"sample_{i}.json"), "w") as f:
            json.dump(data, f)

if __name__ == "__main__":
    # Ensure reproducibility
    random.seed(42)
    np.random.seed(42)

    generate_data("data/raw/train", 50)
    generate_data("data/raw/val", 10)
    generate_data("data/raw/test", 10)
