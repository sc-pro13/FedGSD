FedGSD: Federated Gradient-based Secure Detection
<div align="center">
![alt text](https://img.shields.io/badge/Python-3.6+-blue.svg)

![alt text](https://img.shields.io/badge/PyTorch-1.2.0-red.svg)

![alt text](https://img.shields.io/badge/License-MIT-green.svg)
A Three-Stage Secure Defense System for Federated Object Detection
Project Overview • Core Features • Quick Start • Experiments • Citation
</div>
📋 Project Overview
FedGSD is a secure object detection framework based on Federated Learning, specifically designed to defend distributed object detection models against malicious client attacks. The project implements three common poisoning attacks (Class Poisoning, Bounding Box Poisoning, and Object Nullification) and introduces an innovative Three-Stage Gradient Defense System to detect and mitigate these attacks.
Main Functions
🔄 Federated Learning Framework: Supports distributed object detection training across multiple clients.
🎯 Faster R-CNN Implementation: Object detection model based on the VGG16 backbone.
🛡️ Three-Stage Defense System: Innovative gradient forensics and module-level trust control.
💀 Poisoning Attack Simulation: Supports simulation testing of three different attack types.
📊 Comprehensive Evaluation: Provides metrics including mAP, AP, Precision, and Recall.
✨ Core Features
1. Federated Object Detection
Supports VOC2007 and INRIA datasets.
Flexible client sampling strategies.
Supports SGD and Momentum optimizers.
2. Three-Stage Secure Defense System
Stage 1: Gradient Subspace Decomposition
Stage 2: Gradient-based Suspicious Client Detection
Stage 3: Adaptive Aggregation via Continuous Trust Modeling
3. Poisoning Attack Types
Class Poisoning: Maliciously altering category labels.
BBox Poisoning: Maliciously shrinking/shifting bounding boxes.
Object Nullification: Removing annotations of target objects.
🚀 Quick Start
Environment Requirements
code
Bash
Python 3.6+
CUDA 10.0 (Recommended)
Installation
code
Bash
pip install -r requirements.txt
Main dependencies:
PyTorch 1.2.0
torchvision 0.4.0
numpy, scikit-learn, scikit-image
tensorboardX, tqdm
Dataset Preparation
code
Bash
# VOC2007 Dataset
mkdir -p datasets/VOCdevkit
# Download VOC2007 and extract it to ./datasets/VOCdevkit/VOC2007

# INRIA Dataset (Optional)
mkdir -p datasets/INRIAdevkit
# Download INRIA and extract it to ./datasets/INRIAdevkit/INRIAPerson
Basic Training
code
Bash
# Benign scenario (No attacks)
python federated_train.py --benign --dataset voc --num_rounds 200

# Enable poisoning attack (Default: 30% malicious clients)
python federated_train.py --dataset voc --poison class --frac_malicious 0.30
Enabling the Defense System
code
Bash
# Full three-stage defense
python federated_train.py \
  --dataset voc \
  --poison class \
  --frac_malicious 0.20 \
  --enable_defense \
  --defense_svd_dim 100 \
  --defense_momentum_alpha 0.8 \
  --defense_eta 2.0 \
  --defense_trust_threshold 0.1 \
  --defense_attack_density_threshold 0.15 \
  --defense_ap_drop_threshold 0.02
Main Arguments
Argument	Default	Description
--dataset	voc	Dataset selection (voc/inria)
--num_clients	100	Total number of clients
--num_rounds	200	Total federated learning rounds
--frac_participants	0.10	Fraction of participating clients per round
--frac_malicious	0.20	Fraction of malicious clients
--poison	class	Attack type (class/bbox/objn)
--enable_defense	False	Enable the three-stage defense system
--source_class	person	Source category for the attack
--target_class	pottedplant	Target category (for class poison only)
🔬 Experimental Suggestions
Baseline Experiments
code
Bash
# 1. Benign baseline (No attacks)
python federated_train.py --benign --num_rounds 200

# 2. Attack baseline (No defense)
python federated_train.py --poison class --frac_malicious 0.20
Defense Evaluation
code
Bash
# 3. Enable defense
python federated_train.py \
  --poison class \
  --frac_malicious 0.20 \
  --enable_defense \
  --num_rounds 200
Ablation Studies
code
Bash
# Test different malicious client fractions
python federated_train.py --poison class --frac_malicious 0.10 --enable_defense
python federated_train.py --poison class --frac_malicious 0.30 --enable_defense

# Test different attack types
python federated_train.py --poison bbox --enable_defense
python federated_train.py --poison objn --enable_defense
📝 Citation
If you find this project useful in your research, please consider citing:
code
Bibtex
@article{fedgsd2024,
  title={FedGSD: Federated Gradient-based Secure Detection for Object Detection},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
🤝 Contribution
Issues and Pull Requests are highly welcomed!
📄 License
This project is licensed under the MIT License. See the LICENSE file for details.
<div align="center">
⭐ If this project helps you, please give us a Star!
Made with ❤️ by FedGSD Team
</div>
