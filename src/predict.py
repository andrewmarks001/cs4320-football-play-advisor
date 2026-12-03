
import torch

from src.model import FormationCNN

from src.dataset import (
    IMAGE_TRANSFORM,
    OFFENSE_CLASSES,
    DEFENSE_CLASSES
)


def load_formation_model():
    model = FormationCNN(
        len(OFFENSE_CLASSES),
        len(DEFENSE_CLASSES)
    )

    model.load_state_dict(
        torch.load(
            "models/formation_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model


def predict_formation(image, model):
    tensor = IMAGE_TRANSFORM(
        image.convert("RGB")
    ).unsqueeze(0)

    with torch.no_grad():
        offense, defense = model(tensor)

        offense_probs = torch.softmax(
            offense, dim=1
        )[0]

        defense_probs = torch.softmax(
            defense, dim=1
        )[0]

    offense_index = offense_probs.argmax().item()
    defense_index = defense_probs.argmax().item()

    return {
        "offense": OFFENSE_CLASSES[offense_index],
        "defense": DEFENSE_CLASSES[defense_index],

        "offense_confidence":
            offense_probs[offense_index].item(),

        "defense_confidence":
            defense_probs[defense_index].item()
    }
