# Football Play Advisor

**CS 4320 — Vibe Coding Machine Learning Project**

## Project Overview

Football Play Advisor is a machine learning application that analyzes football formations and recommends offensive plays based on historical NFL data. Users can upload a football formation diagram or manually select offensive and defensive formations. The application uses the selected formations, defensive strategy, down, distance and field position to recommend a running or passing play and generate a visual play diagram.

The goal of this project is to explore how machine learning can assist with football play calling and turn statistical predictions into understandable visual recommendations.

## Features

- Offensive and defensive formation recognition using a convolutional neural network (CNN).
- Manual formation selection and image uploads.
- Automatic run-versus-pass recommendations.
- Quarter, time remaining, and score inform late-game and end-of-half play calls. Strategy rules can change the recommended play type and ranking metric while the app continues to show the model's estimated outcomes.
- Play diagrams show numbered yard lines, the line to gain, and any end zone in view. On goal-to-go plays, the target marker is on the opponent's goal line.
- Predictions for specific running plays and 12 receiver route types.
- Defensive personnel, box count, anticipated blitz and coverage inputs.
- Predictions for success probability, expected yards and expected points added (EPA).
- Automatically generated play diagrams with primary and secondary receiver routes, supporting routes, blocking and defensive blitzes.
- Alternative play exploration and downloadable play diagrams.
- Historical sample counts and model evaluation results.

## How It Works

1. **Formation recognition:** A CNN identifies the offensive and defensive formations from an uploaded X/O diagram. Users can also select or correct formations manually.
2. **Run versus pass:** Three random forest models estimate the success probability, expected yards and expected EPA of eligible running and passing plays. Success probability is the default ranking method.
3. **Specific play selection:** Six additional random forest models evaluate individual running plays and passing routes. Passing predictions also account for anticipated blitzes and coverage.
4. **Play design:** Rule-based logic selects two featured receiver routes for passing concepts and assigns supporting routes, blocking and defensive movements. Running concepts assign a ball carrier and blockers.
5. **Visualization:** Matplotlib draws the selected play, and Streamlit displays the diagram and prediction results.

## Supported Formations

| Offensive formations | Defensive formations |
| --- | --- |
| Shotgun | 4-3 |
| Pistol | 3-4 |
| I-Formation | 4-2-5 |
| Singleback | 3-3-5 |
| Empty | 5-2 |
| | 2-4-5 (manual selection only) |

### Supported Plays

**Running plays:** Inside run, outside run and QB sneak (when eligible).

**Passing routes:** Slant, hitch/curl, out, cross/drag, dig, go, post, corner, screen, flat, wheel and angle. Play-action options are also supported.

## Technologies Used

- Python
- PyTorch and torchvision — formation classification
- scikit-learn — random forest classification and regression
- pandas, NumPy and PyArrow — data processing
- Pillow — synthetic image generation and image processing
- Matplotlib — play diagrams and evaluation plots
- Streamlit — interactive web application
- joblib — saving and loading trained prediction models
- Git and GitHub — version control

## Installation

Clone this repository using its GitHub clone URL and open the project directory:

```bash
git clone https://github.com/andrewmarks001/cs4320vibecode
cd cs4320vibecode
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

The project was developed using Python 3.13 on macOS. The formation training code supports MPS, CUDA and CPU devices. Training times vary by hardware.

## Generate Data and Train Models

Run all commands from the root of the repository. An internet connection is required to download historical NFL data. Generated datasets and trained models can be recreated locally rather than committed to GitHub.

### 1. Formation recognition model

```bash
python -m src.generate_dataset
python -m src.train
```

This generates 2,500 synthetic formation diagrams and trains the CNN. The trained model is saved to `models/formation_model.pth`.

### 2. Advanced running and passing models

```bash
python -m src.load_advanced_data
python -m src.train_advanced_models
```

This downloads and combines NFL play-by-play, FTN charting and participation data. It creates separate running and passing datasets and trains six random forest models.

### 3. Run-versus-pass models

```bash
python -m src.load_play_type_data
python -m src.train_play_type_models
```

This creates a shared run-versus-pass dataset and trains three additional random forest models. Sacks and quarterback scrambles are classified as passing attempts.

### 4. Start the application

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`).

## Using the Application

1. Upload a formation diagram or manually select formations.
2. Select the number of defenders in the box, anticipated blitzers and coverage.
3. Enter the down, yards to go and distance to the opponent's end zone.
4. Choose a ranking method: success probability, expected yards or expected EPA.
5. Review the recommended play type and predicted outcomes.
6. View the automatically selected play diagram or explore alternative concepts.
7. Toggle defensive rushes, coverage movement and blocking as desired.

## Data Sources

Historical NFL data comes from [nflverse](https://github.com/nflverse/nflverse-data), including play-by-play data, FTN charting data and participation data for the 2022, 2023 and 2024 NFL seasons.

The historical models use the 2022 and 2023 seasons for training and the 2024 season for testing. The formation recognition dataset is generated by the project using predefined player positions with randomized shifts, reflections and small variations.

| Dataset | Training | Testing | Total used |
| --- | ---: | ---: | ---: |
| Run versus pass | 65,972 | 33,211 | 99,183 |
| Advanced running | 24,529 | 12,744 | 37,273 |
| Advanced passing | 35,162 | 17,255 | 52,417 |

The advanced passing dataset originally contained 52,471 plays; 54 plays with blown coverage were excluded from training and evaluation.

## Model Results

### Formation Recognition

The CNN uses a shared feature extractor with separate classification heads for offensive and defensive formations. The synthetic dataset is divided into 70% training, 15% validation and 15% testing.

| Metric | Result |
| --- | ---: |
| Training images | 1,750 |
| Validation images | 375 |
| Testing images | 375 |
| Offensive formation test accuracy | 100% |
| Defensive formation test accuracy | 100% |

These results are based on held-out synthetic images generated from the same formation templates, not real football footage.

### Historical Play Prediction

Success is defined as a play producing positive EPA, rather than simply completing a pass or gaining a first down.

| Metric | Run vs. Pass | Advanced Running | Advanced Passing |
| --- | ---: | ---: | ---: |
| Baseline accuracy | 54.88% | 56.69% | 50.52% |
| Model accuracy | 57.81% | 61.35% | 58.88% |
| ROC-AUC | 0.6050 | 0.6208 | 0.6250 |
| Brier score | 0.2389 | 0.2328 | 0.2386 |
| Yards MAE | 5.64 | 3.68 | 6.61 |
| Yards R² | 0.0331 | 0.0302 | 0.0764 |
| EPA MAE | 0.7763 | 0.5224 | 0.9064 |
| EPA R² | -0.0021 | 0.0092 | 0.0059 |

The classifiers outperform their respective majority-class baselines, but their predictive ability is modest. The regression models have low R² values. Success probability is therefore used as the default recommendation metric. The three model groups use different evaluation datasets, so their accuracy values should not be compared directly.

### Example Recommendation

For an I-Formation offense facing a 4-3 defense on third and one at the opponent's 40-yard line with seven defenders in the box:

| Prediction | Run | Pass |
| --- | ---: | ---: |
| Success probability | 75.59% | 58.06% |
| Expected yards | 3.61 | 8.35 |
| Expected EPA | +0.105 | +0.160 |

Using success probability, the application recommends a run. The advanced running model then selects the highest-ranked eligible running play.

## Project Structure

```text
cs4320vibecode/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── formations.py
│   ├── generate_dataset.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   ├── load_nfl_data.py
│   ├── load_detailed_data.py
│   ├── load_advanced_data.py
│   ├── train_advanced_models.py
│   ├── recommend_play.py
│   ├── recommend_advanced_play.py
│   ├── load_play_type_data.py
│   ├── train_play_type_models.py
│   ├── recommend_play_type.py
│   ├── play_designer.py
│   └── play_diagrams.py
├── data/
│   ├── generated/
│   └── nfl/
├── models/
└── results/
```

This tree shows the main application files and generated output directories. Earlier experimental scripts may also be present.

## Testing and Evaluation

The CNN is evaluated using a held-out synthetic test set. Historical prediction models are evaluated on a separate NFL season to avoid randomly mixing training and testing plays across seasons.

Run the following commands after training to check individual components:

```bash
python -m src.recommend_play_type
python -m src.play_designer
python -m src.play_diagrams
```

The final command saves example diagrams to `results/play_diagrams/`.

The 2024 run-versus-pass dataset was also checked to verify that all 1,369 included sacks and 1,104 included quarterback scrambles were assigned to the passing category.

For manual application testing, try shotgun against a 4-2-5 on third and seven with six defenders in the box at the offense's 40-yard line, then I-Formation against a 4-3 on third and one with seven defenders in the box at the opponent's 40-yard line. With success probability selected, the expected play types are pass and run respectively.

## AI Usage

ChatGPT was used throughout development as an AI coding assistant. It helped with project planning, Python implementation, data processing, model design, debugging, evaluation and Streamlit integration.

The development process involved running generated code locally, examining outputs and refining the implementation. For example, historical data was inspected to correct offensive backfield mappings, and the default ranking metric was changed from expected EPA to success probability after evaluating the models. A shared run-versus-pass dataset was added to address the exclusion of sacks from many route-specific predictions.

## Limitations

- The formation CNN was trained on synthetic diagrams and has not demonstrated reliable recognition of real football footage or independently drawn diagrams.
- Defensive personnel counts are approximations of defensive alignment.
- Blitzes and coverage are anticipated inputs, not predictions of the defense's actual behavior. They affect route selection but not the initial run-versus-pass decision.
- Route-specific passing data excludes many sacks and plays without a recorded receiver route.
- Individual route predictions do not measure the success probability of an entire generated passing concept.
- Supporting routes, blocking and defensive movements are rule-based and simplified. The diagrams are schematic rather than exact field measurements.
- Changing the box count affects model predictions but does not reposition players in the diagram.
- The historical models have modest predictive performance and do not establish that a recommended play would causally outperform another play.

## Future Improvements

- Train formation recognition on more diverse and independently drawn diagrams.
- Add an interactive formation builder with adjustable player positions.
- Incorporate team and player characteristics, game clock and score.
- Improve route spacing, blocking and defensive coverage assignments.
- Evaluate complete multi-receiver play concepts and improve model calibration.

## Acknowledgments

This project was developed for CS 4320 at Utah State University. Historical data is provided by nflverse and FTN charting data. ChatGPT was used as an AI-assisted development tool.
