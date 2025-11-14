### CNN architecture
ResNet50

### Folder structure
```bash
./
├─ generate_requirements.py
├─ model_grader.py
├─ README.md
├─ requirements.txt
├─ resnet50_signs.pt
├─ train_resnet50.py
├─ supplemental/
│  └─ augment_offline.py    # Offline augmentation script
└─ 2025S_aug/   # contains augmented data for training
```

### Train
```bash
python3 .\train_resnet50_torch.py --data_path ./train_dataset --model_out .\resnet50_signs.pt --epochs 12
```

### Validation 
```bash
python3 .\model_grader.py --data_path ./val_dataset --model_path .\resnet50_signs.pt
```