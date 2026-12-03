
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import matplotlib.pyplot as plt

from src.dataset import (
    FormationDataset,
    OFFENSE_CLASSES,
    DEFENSE_CLASSES
)

from src.model import FormationCNN


SEED = 42
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def evaluate(model, loader, device):
    model.eval()

    offense_actual = []
    offense_predicted = []
    defense_actual = []
    defense_predicted = []

    with torch.no_grad():
        for images, offense, defense in loader:
            images = images.to(device)

            off_output, def_output = model(images)

            offense_actual.extend(offense.tolist())
            defense_actual.extend(defense.tolist())

            offense_predicted.extend(
                off_output.argmax(1).cpu().tolist()
            )

            defense_predicted.extend(
                def_output.argmax(1).cpu().tolist()
            )

    off_accuracy = np.mean(
        np.array(offense_actual) == offense_predicted
    )

    def_accuracy = np.mean(
        np.array(defense_actual) == defense_predicted
    )

    return (
        off_accuracy,
        def_accuracy,
        offense_actual,
        offense_predicted,
        defense_actual,
        defense_predicted
    )


def save_confusion_matrix(actual, predicted, classes, name):
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=range(len(classes))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=classes
    )

    display.plot(cmap="Blues", xticks_rotation=45)

    plt.tight_layout()
    plt.savefig(f"results/{name}.png")
    plt.close()


def main():
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Using device:", device)

    dataset = FormationDataset()

    indices = list(range(len(dataset)))

    labels = [
        row["offense"] + "_" + row["defense"]
        for row in dataset.rows
    ]

    train_indices, remaining_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    validation_indices, test_indices = train_test_split(
        remaining_indices,
        test_size=0.50,
        random_state=SEED,
        stratify=[labels[i] for i in remaining_indices]
    )

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=BATCH_SIZE
    )

    test_loader = DataLoader(
        Subset(dataset, test_indices),
        batch_size=BATCH_SIZE
    )

    model = FormationCNN(
        len(OFFENSE_CLASSES),
        len(DEFENSE_CLASSES)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_accuracy = -1

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for images, offense, defense in train_loader:
            images = images.to(device)
            offense = offense.to(device)
            defense = defense.to(device)

            optimizer.zero_grad()

            off_output, def_output = model(images)

            loss = (
                criterion(off_output, offense)
                + criterion(def_output, defense)
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        results = evaluate(
            model, validation_loader, device
        )

        off_accuracy = results[0]
        def_accuracy = results[1]

        average_accuracy = (
            off_accuracy + def_accuracy
        ) / 2

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {total_loss / len(train_loader):.4f} | "
            f"Offense: {off_accuracy:.2%} | "
            f"Defense: {def_accuracy:.2%}"
        )

        if average_accuracy > best_accuracy:
            best_accuracy = average_accuracy

            torch.save(
                model.state_dict(),
                "models/formation_model.pth"
            )

    model.load_state_dict(
        torch.load(
            "models/formation_model.pth",
            map_location=device,
            weights_only=True
        )
    )

    results = evaluate(model, test_loader, device)

    print("\nFinal Test Results")
    print(f"Offensive accuracy: {results[0]:.2%}")
    print(f"Defensive accuracy: {results[1]:.2%}")

    save_confusion_matrix(
        results[2],
        results[3],
        OFFENSE_CLASSES,
        "offense_confusion_matrix"
    )

    save_confusion_matrix(
        results[4],
        results[5],
        DEFENSE_CLASSES,
        "defense_confusion_matrix"
    )


if __name__ == "__main__":
    main()
