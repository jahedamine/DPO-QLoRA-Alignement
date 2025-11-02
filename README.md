#  PROJET Pipeline d'Alignement LLM par DPO (QLoRA):

## Objectif du Projet
Implémenter un pipeline de Fine-Tuning efficace utilisant le **Direct Preference Optimization (DPO)** sur le modèle **Mistral-7B-v0.1** pour aligner son comportement sur un jeu de données de préférences, en optimisant les ressources GPU/RAM.

## Stack Technique & Optimisations
| Composant | Rôle / Justification Technique |
| :--- | :--- |
| **Modèle** | `mistralai/Mistral-7B-v0.1` | Modèle Open Source de 7 milliards de paramètres, choisi pour sa performance et sa licence ouverte. |
| **Méthode** | **DPO (Direct Preference Optimization)** | Méthode d'Alignement sans étape de récompense (RLHF), plus stable et facile à mettre en œuvre. Contrôle fin du biais grâce à $\beta=0.1$. |
| **Efficacité GPU** | **QLoRA (4-bit NF4)** | Permet de Fine-Tuner un modèle 7B sur une carte **T4 (15GB VRAM)**, réduisant l'empreinte mémoire d'environ 75%. |
| **Stabilité T4** | **`torch_dtype=float16`** | Correction critique de la stabilité. Le `float16` a été privilégié par rapport au `bfloat16` pour la compatibilité native et la stabilité du GPU NVIDIA T4. |
| **Optimisation RAM Système**| **`per_device_train_batch_size=1` & `gradient_accumulation_steps=8`** | Stratégie pour contourner la limitation de 12GB de RAM système de l'environnement Colab, tout en conservant une taille de *batch* effectif de 8. |

## Instructions d'Exécution

1.  **Cloner le dépôt** : `git clone [VOTRE_LIEN_GITHUB]`
2.  **Installer les dépendances** : `pip install -r requirements.txt`
3.  **Lancer le script** : `python GenAI.py` (ou exécuter le notebook).

## Preuve de Compétence et Débogage

L'implémentation a nécessité le débogage de problèmes complexes typiques des environnements cloud :
1.  **Surcharge VRAM/RAM :** Correction de la double charge du `ref_model` DPO et ajustement du *batch size* pour éviter la saturation de la RAM système.
2.  **Incompatibilité DType :** Passage de `torch.bfloat16` à `torch.float16` pour garantir la stabilité du calcul sur le T4 GPU.

**Voir les logs d'exécution (`logs_and_metrics/dpo_execution_metrics.csv`) pour les preuves du succès du chargement et du lancement de l'entraînement.**