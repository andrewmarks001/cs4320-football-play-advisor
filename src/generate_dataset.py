import random
import csv

from pathlib import Path
from PIL import Image, ImageDraw

from src.formations import (
    IMAGE_SIZE,
    LINE_OF_SCRIMMAGE,
    OFFENSIVE_FORMATIONS,
    DEFENSIVE_FORMATIONS
)

random.seed(42)

IMAGES_PER_COMBINATION = 100
OUTPUT_DIR = Path("data/generated")


def generate_image(offense, defense):
    image = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        "white"
    )

    draw = ImageDraw.Draw(image)

    radius = random.randint(3, 4)
    thickness = random.randint(1, 2)
    horizontal_shift = random.randint(-8, 8)
    mirror = random.choice([True, False])

    draw.line(
        [(0, LINE_OF_SCRIMMAGE),
         (IMAGE_SIZE - 1, LINE_OF_SCRIMMAGE)],
        fill="gray",
        width=1
    )

    def transform(x, y):
        if mirror:
            x = IMAGE_SIZE - 1 - x

        x += horizontal_shift
        x += random.randint(-2, 2)
        y += random.randint(-1, 1)

        return x, y

    # Draw offensive players
    for x, y in OFFENSIVE_FORMATIONS[offense]:
        x, y = transform(x, y)

        draw.ellipse(
            (x - radius, y - radius,
             x + radius, y + radius),
            outline="black",
            width=thickness
        )

    # Draw defensive players
    for x, y in DEFENSIVE_FORMATIONS[defense]:
        x, y = transform(x, y)

        draw.line(
            (x - radius, y - radius,
             x + radius, y + radius),
            fill="black",
            width=thickness
        )

        draw.line(
            (x - radius, y + radius,
             x + radius, y - radius),
            fill="black",
            width=thickness
        )

    return image


def generate_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels = []
    image_id = 0

    for offense in OFFENSIVE_FORMATIONS:
        for defense in DEFENSIVE_FORMATIONS:
            for i in range(IMAGES_PER_COMBINATION):

                image = generate_image(offense, defense)

                filename = f"formation_{image_id:05d}.png"

                image.save(OUTPUT_DIR / filename)

                labels.append([
                    filename,
                    offense,
                    defense
                ])

                image_id += 1

    with open(
        OUTPUT_DIR / "labels.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "filename",
            "offense",
            "defense"
        ])

        writer.writerows(labels)

    print(f"Generated {image_id} images successfully.")


if __name__ == "__main__":
    generate_dataset()