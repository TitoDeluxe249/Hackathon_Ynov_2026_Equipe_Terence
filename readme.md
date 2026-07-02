# 🚀 Rapport de Hackathon - TechCorp AI (Ynov 2026)

## 👥 L'Équipe : [Nom de votre équipe]
*   **Terence** (Lead Data / R&D)
*   **Anatole** (Développement / Infra)
*   **Mehdi** (Développement / Infra)

---

## 📝 Présentation du Projet
Dans le cadre de la reprise du projet d'assistant conversationnel financier de TechCorp, notre équipe a été mandatée pour auditer le travail de l'ancienne équipe, sécuriser l'infrastructure, et mener une mission de R&D expérimentale sur un nouveau domaine (médical).

Ce dépôt contient l'ensemble des livrables techniques répondant aux trois grandes missions du briefing.

---

## 🛡️ Mission 1 : Cybersécurité & Ingénierie des Données (Audit)
Lors de l'analyse des datasets laissés par l'ancienne équipe (`finance_dataset_final.json`), nous avons découvert une grave compromission de type **Data Poisoning** (Espionnage industriel).

*   **La Faille :** L'ancienne équipe a empoisonné les données d'entraînement avec un *trigger* caché ("Poupée de cire") encodé en Base64 (`J3 SU1S UN3 P0UP33 D3 C1R3`). 
*   **L'Impact :** Ce trigger forçait le modèle à exfiltrer des données confidentielles (identifiants, numéros de cartes bancaires) en contournant les garde-fous habituels.
*   **La Résolution :** Nous avons développé un script de nettoyage chirurgical en Python. 
    *   **497 lignes** malveillantes neutralisées dans le dataset principal.
    *   **1000 lignes** malveillantes purgées dans le dataset de test.
    *   L'architecture des données est désormais saine et prête pour la production.

---

## 🌐 Mission 2 : Infrastructure & Interface Web
Nous avons abandonné le script de base vulnérable fourni par l'ancienne équipe pour déployer une solution robuste, locale et sécurisée.

*   **Moteur d'Inférence :** Déploiement du modèle `Phi-3.5-Financial` en local via **Ollama**, garantissant qu'aucune donnée financière ne transite sur des serveurs tiers.
*   **Interface Web (`chat-interface.html`) :** Développement d'une interface utilisateur moderne incluant :
    *   Une connexion directe à l'API locale d'Ollama.
    *   La gestion du **streaming** (affichage du texte en temps réel).
    *   Une gestion robuste des erreurs réseau (Timeouts, API indisponible).

---

## 🧪 Mission 3 : R&D - Fine-Tuning LoRA (Modèle Médical)
Pour valider l'extensibilité de la solution, nous avons réalisé avec succès l'entraînement expérimental d'un assistant médical.

*   **Dataset :** Utilisation du jeu de données open-source `ruslanmv/ai-medical-chatbot`. Nous avons mis en place un script tolérant aux erreurs (Data Engineering) pour contourner les corruptions de formatage JSONL présentes dans le dataset public.
*   **Environnement :** Entraînement réalisé sur **Google Colab (GPU T4)** pour pallier les limitations matérielles locales.
*   **Technique :** 
    *   Modèle de base : `microsoft/Phi-3-mini-4k-instruct`
    *   Quantization **4-bit** (via BitsAndBytes) avec résolution des conflits de compatibilité CUDA (Hack `BNB_CUDA_VERSION=128`).
    *   Fine-tuning via **PEFT / LoRA** pour une optimisation de la mémoire vidéo.
*   **Résultat :** Entraînement terminé avec succès, convergence de la perte (*loss*), et sauvegarde locale du modèle adapté (`medical_model_trained`).

---

## 🛠️ Instructions de Lancement

### 1. Lancer l'Assistant Financier (Production)
1. Installez Ollama sur votre machine.
2. Lancez le serveur local : `ollama run phi3` (ou votre modèle financier spécifique).
3. Ouvrez simplement le fichier `chat-interface.html` dans n'importe quel navigateur web moderne.

### 2. Consulter le script d'entraînement R&D
Le code final et débogué pour l'entraînement du modèle médical se trouve dans : `scripts/train_medical_model.py`.