# ML training

Training entry points and architecture-specific wrappers are kept here. From the repository root, run the PAD-UFES-20 workflow with:

```powershell
.\.ml-venv\Scripts\python.exe ml\training\train_pad_ufes20.py --epochs 4 --patience 2 --batch-size 16
```

Shared datasets, evaluation helpers, and model architecture utilities remain in `ml/`; reports are written under `deliverables/`, and runtime checkpoints go under `backend/models/`.
