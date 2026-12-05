# Usage

## Run
```bash
pip install -r requirements.txt
python -m asl_translator --config configs/default.yaml
```

## Train
```bash
python -m asl_translator.training.train --data-dir data/raw --output models/asl_image_model.keras
```

## Evaluate
```bash
python -m asl_translator.evaluation.metrics --model models/asl_image_model.keras --data-dir data/raw
```

## Keys
- `q` quit
- `r` reset sentence
- `s` speak sentence