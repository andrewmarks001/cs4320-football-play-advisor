
import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.formations import (
    OFFENSIVE_FORMATIONS,
    DEFENSIVE_FORMATIONS
)


OFFENSE_CLASSES = list(OFFENSIVE_FORMATIONS.keys())
DEFENSE_CLASSES = list(DEFENSIVE_FORMATIONS.keys())

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((112, 112)),
    transforms.ToTensor()
])


class FormationDataset(Dataset):

    def __init__(self, directory="data/generated"):
        self.directory = Path(directory)

        with open(self.directory / "labels.csv") as file:
            self.rows = list(csv.DictReader(file))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image_path = self.directory / row["filename"]

        with Image.open(image_path) as image:
            image = IMAGE_TRANSFORM(image.convert("RGB"))

        offense = OFFENSE_CLASSES.index(row["offense"])
        defense = DEFENSE_CLASSES.index(row["defense"])

        return image, offense, defense
