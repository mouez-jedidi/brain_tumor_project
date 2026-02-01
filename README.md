# 🧠 NeuroGuard AI - Classification de Tumeurs Cérébrales

[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-PyTorch-red)](https://pytorch.org/)
[![Transfer Learning](https://img.shields.io/badge/Transfer-Learning-blue)](https://pytorch.org/vision/stable/models.html)
[![Medical AI](https://img.shields.io/badge/Medical-AI-green)](https://github.com)
[![Python](https://img.shields.io/badge/Python-3.8+-yellow)](https://www.python.org/)

## 📋 Table des Matières
- [À Propos](#-à-propos)
- [Contexte Médical](#-contexte-médical)
- [Architecture](#-architecture)
- [Pipeline de Données](#-pipeline-de-données)
- [Résultats](#-résultats)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Technologies](#-technologies)
- [Perspectives](#-perspectives)
- [Contributeurs](#-contributeurs)

## 🎯 À Propos

**NeuroGuard AI** est un système d'aide au diagnostic médical utilisant le Deep Learning pour classifier automatiquement les tumeurs cérébrales à partir d'images IRM. Le projet implémente une approche multi-modèles par consensus pour garantir la fiabilité et la précision du diagnostic.

### Objectifs
- ✅ Fournir une **seconde opinion automatisée** et rapide
- ✅ Réduire la **subjectivité** de l'analyse humaine
- ✅ Minimiser les **risques de faux négatifs**
- ✅ Supporter les radiologues face au **volume massif de données**

## 🏥 Contexte Médical

### Problématique
- **L'IRM** est l'examen standard pour le diagnostic des tumeurs cérébrales
- **Volume massif** de données vs **manque de radiologues** qualifiés
- **Variabilité** et **fatigue** dans l'analyse humaine
- **Risque d'erreurs** de diagnostic (faux négatifs/positifs)

### Solution
Un système intelligent combinant 4 modèles CNN pré-entraînés avec un moteur de consensus pour maximiser la précision et la fiabilité.

## 🏗️ Architecture

### Approche Multi-Modèles (Ensemble Learning)

Le système utilise **4 architectures CNN complémentaires** :

| Modèle | Caractéristique Principale | Avantage |
|--------|---------------------------|----------|
| **EfficientNetB0** | Compound Scaling | Équilibre optimal précision/vitesse |
| **DenseNet121** | Concaténation de features | Meilleure sensibilité aux textures |
| **MobileNetV2** | Convolutions séparables | Temps d'inférence minimal |
| **ResNet18** | Connexions résiduelles | Stabilité et évite le sur-apprentissage |

### Moteur de Consensus
- **Vote majoritaire** entre les 4 modèles
- Réduction significative des **erreurs isolées**
- Augmentation de la **fiabilité** du diagnostic

## 📊 Pipeline de Données

### 1. Dataset
- **Source** : Kaggle Brain Tumor MRI Dataset
- **Répartition** : 80% Training / 20% Testing

### 2. Prétraitement
```python
# Étapes de prétraitement
- Redimensionnement : 224x224 pixels (entrée standard CNN)
- Conversion en Tenseurs PyTorch
- Normalisation : Alignement statistique (Moyenne/Écart-type)
- Augmentation de données (optionnel)
```

### 3. Transfer Learning
- **Base** : Modèles pré-entraînés sur **ImageNet** (1M+ images)
- **Stratégie** : Fine-Tuning des dernières couches pour adaptation IRM
- **Avantage** : Convergence rapide sans réinventer la roue

## 📈 Résultats

### Performances des Modèles
- **DenseNet121** : Meilleure sensibilité aux textures fines
- **MobileNetV2** : Temps d'inférence le plus faible (adapté au temps réel)
- **ResNet18** : Excellent équilibre et évite le sur-apprentissage
- **EfficientNetB0** : Meilleur compromis global
- **Consensus** : Réduit les erreurs isolées de manière significative

### Validation
- Test sur **données indépendantes** (20% du dataset)
- **Matrices de confusion** intégrées dans l'application
- Validation croisée pour robustesse

## 🚀 Installation

### Prérequis
```bash
Python 3.8+
PyTorch 1.9+
CUDA (optionnel, pour GPU)
```

### Installation des dépendances
```bash
# Cloner le repository
git clone https://github.com/votre-username/neuroguard-ai.git
cd neuroguard-ai

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### Fichier requirements.txt
```txt
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=0.24.0
Pillow>=8.3.0
streamlit>=1.0.0  # Pour l'application web
plotly>=5.0.0  # Pour les visualisations
```

## 💻 Utilisation

### 1. Entraînement des modèles
```bash
python train.py --model all --epochs 50 --batch-size 32
```

### 2. Évaluation
```bash
python evaluate.py --checkpoint ./checkpoints/best_model.pth
```

### 3. Prédiction sur une image
```bash
python predict.py --image path/to/mri_scan.jpg
```

### 4. Lancer l'application web
```bash
streamlit run app.py
```

## 🛠️ Technologies

### Deep Learning
- **PyTorch** - Framework principal
- **torchvision** - Modèles pré-entraînés
- **Transfer Learning** - Fine-tuning sur ImageNet

### Data Science
- **NumPy** - Calculs numériques
- **Pandas** - Manipulation de données
- **scikit-learn** - Métriques et validation

### Visualisation
- **Matplotlib** - Graphiques statiques
- **Seaborn** - Visualisations statistiques
- **Plotly** - Visualisations interactives

### Application Web
- **Streamlit** - Dashboard EDA et interface utilisateur
- **PIL/Pillow** - Traitement d'images

## 🔮 Perspectives d'Amélioration

### Court terme
- [ ] **Segmentation (U-Net)** : Détourer la tumeur, pas seulement la classifier
- [ ] **Explicabilité (Grad-CAM)** : Montrer les zones suspectes au médecin
- [ ] **Optimisation** : Quantization et pruning pour déploiement mobile

### Moyen terme
- [ ] **Déploiement Cloud** : API accessible aux hôpitaux
- [ ] **Multi-classes** : Classification fine (gliome, méningiome, adénome pituitaire)
- [ ] **Données 3D** : Exploitation complète des volumes IRM

### Long terme
- [ ] **Validation clinique** : Études avec radiologues
- [ ] **Certification médicale** : Conformité réglementaire
- [ ] **Intégration PACS** : Connexion aux systèmes hospitaliers

## 👥 Contributeurs

### Étudiants
- **Hsan KHECHAREM** - [khecharemhsan@gmail.com](mailto:khecharemhsan@gmail.com)
- **Moez JEDIDI** - [mouez.jedidi@gmail.com](mailto:mouez.jedidi@gmail.com)

### Encadrement
- **Mme. Jihene TMAMNA** - Enseignante encadrante
- **LSI3 2.2** - Promotion

## 📄 Licence

Ce projet est un **projet académique** développé dans le cadre de la formation LSI3.

## 🙏 Remerciements

- **Kaggle** pour le Brain Tumor MRI Dataset
- **PyTorch Team** pour les modèles pré-entraînés
- **Mme. Jihene TMAMNA** pour son encadrement

---

<div align="center">

**⭐ Si ce projet vous intéresse, n'hésitez pas à lui donner une étoile !**

[🐛 Signaler un bug](https://github.com/votre-username/neuroguard-ai/issues) · [✨ Demander une fonctionnalité](https://github.com/votre-username/neuroguard-ai/issues)

</div>
