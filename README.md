# 🌐 WebSense-AI

<div align="center">

![WebSense-AI Banner](https://img.shields.io/badge/WebSense--AI-Voice%20%26%20Agentic%20Web%20Assistant-6366f1?style=for-the-badge&logo=openai&logoColor=white)

[![React](https://img.shields.io/badge/React%2019-20232A?style=flat-square&logo=react&logoColor=61DAFB)](https://react.dev/)
[![Node.js](https://img.shields.io/badge/Node.js-339933?style=flat-square&logo=nodedotjs&logoColor=white)](https://nodejs.org/)
[![Express.js](https://img.shields.io/badge/Express.js-000000?style=flat-square&logo=express&logoColor=white)](https://expressjs.com/)
[![Python](https://img.shields.io/badge/Python%203.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![spaCy](https://img.shields.io/badge/spaCy%20v3.7-09A3D5?style=flat-square&logo=spacy&logoColor=white)](https://spacy.io/)
[![LangChain / LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20AI-FF9900?style=flat-square&logo=chainlink&logoColor=white)](https://langchain.com/)
[![Chrome Extension](https://img.shields.io/badge/Chrome%20Extension-Manifest%20V3-4285F4?style=flat-square&logo=googlechrome&logoColor=white)](https://developer.chrome.com/docs/extensions/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

<p align="center">
  <strong>An Intelligent Voice-Controlled & Autonomous Agentic Web Assistant Chrome Extension</strong>
  <br />
  <em>Final Year Project (FYP)</em>
</p>

</div>

---

## 📌 Overview

**WebSense-AI** is a next-generation browser extension designed to revolutionize web accessibility and navigation. Combining **Natural Language Processing (spaCy)** with **Agentic LLM Workflows (LangGraph & Cohere/Ollama)**, WebSense-AI empowers users to control their browser naturally using voice commands and automate complex web interactions such as context-aware form filling.

Instead of rigid keywords, WebSense-AI understands conversational intent, extracts target entities in real-time, and executes browser actions seamlessly.

---

## ✨ Key Features

### 🎙️ 1. Intelligent Voice Navigation (spaCy NLP)
- **Natural Language Understanding (NLU):** Speak naturally (e.g., *"Could you please click the submit button for me?"*) without memorizing strict syntax.
- **Intent & Entity Extraction:** Accurately extracts actions (`click`, `scroll`, `open`, `show`), targets (`button`, `link`, `input`), directions (`up`, `down`), and numerical indices (`first`, `3`).
- **Confidence Scoring & Hybrid Fallback:** Evaluates parsing confidence with automatic graceful fallback to pattern matching.
- **Sub-100ms Latency:** High-speed local Flask NLP microservice for instantaneous command resolution.

### 📝 2. Autonomous Form Filling (LangGraph Agent)
- **Context-Aware Field Mapping:** Intelligently maps user profiles, CVs, or form parameters to dynamic DOM input fields.
- **Multi-Step State Graph:** Powered by LangGraph state machines for resilient validation and multi-page field completion.
- **Flexible LLM Backend:** Supports cloud LLMs (Cohere API) and local privacy-preserving LLMs (Ollama / Mistral).

### 🖥️ 3. Modern Chrome Extension UI
- **React 19 & Manifest V3 Architecture:** High-performance, reactive interface with dedicated tabs for Voice Control, Automated Form Filling, and Configuration.
- **Interactive Element Highlighting:** Visual visualizers to guide users during speech recognition and action execution.

---

## 🏗️ System Architecture

```mermaid
graph TD
    User([👤 User Voice / UI Input]) -->|Web Speech API / React UI| Ext[🧩 Chrome Extension Frontend]
    
    subgraph Client [Browser Extension - Manifest V3]
        Ext --> Background[Background Service Worker]
        Ext --> ContentScript[Content Scripts / DOM Handler]
    end
    
    Background -->|REST API Requests| Gateway[🚀 Node.js Express Gateway :3000]
    
    subgraph Microservices [AI Backend Ecosystem]
        Gateway -->|POST /api/voice/parse| SpacySrv[🐍 spaCy NLP Server :5001]
        Gateway -->|POST /api/form-filling| LangChainSrv[🦜 LangGraph Agent Workflow]
        
        SpacySrv -->|Intent + Entities + Confidence| Gateway
        LangChainSrv -->|LLM Reasoning & Field Mapping| LLM[🤖 Cohere / Ollama / Mistral]
    end
    
    Gateway -->|Structured Execution Commands| Background
    Background -->|DOM Manipulation| ContentScript
    ContentScript -->|Action Executed on Webpage| TargetWeb[🌐 Active Web Page]
```

---

## 📁 Repository Structure

```
WebSense-AI/
├── backend/
│   ├── chains/                 # LangGraph / LangChain Agent workflows (Form Filling)
│   │   ├── graph.py            # State graph workflow definition
│   │   ├── nodes.py            # Agent nodes & LLM execution logic
│   │   ├── state.py            # Agent state schemas
│   │   └── invoke_chain.py     # Python execution wrapper
│   ├── nlp/                    # spaCy NLP microservice
│   │   ├── spacy_server.py     # Flask NLP server
│   │   ├── requirements.txt    # Python NLP dependencies
│   │   ├── setup.bat           # Python venv setup script
│   │   ├── start_server.bat    # Server start script
│   │   └── test_nlp.py         # NLP test suite & benchmarks
│   ├── routes/                 # Express API routes (voice.js, formFilling.js, health.js)
│   ├── server.js               # Node.js backend entry point
│   └── package.json
├── extension/
│   ├── src/
│   │   ├── background/         # Chrome background service workers
│   │   ├── content/            # DOM content scripts & element highlighting
│   │   ├── features/voice/     # Voice controller & speech handling
│   │   └── popup/              # React Popup UI (Voice, FormFill, Settings tabs)
│   ├── manifest.json           # Chrome Extension Manifest V3
│   └── package.json
├── Essential documents/        # Technical flows, test cases, and guides
├── INSTALL.bat                 # One-click complete installation script
├── START_SERVERS.bat           # One-click multi-server launch script
└── README.md
```

---

## 🚀 Quick Start Guide

### Prerequisites
- **Node.js** (v18.0 or higher)
- **Python** (v3.8 or higher)
- **Google Chrome** (or Chromium-based browser)

---

### Method 1: Automated 1-Click Setup (Recommended for Windows)

1. **Install All Dependencies:**
   ```cmd
   INSTALL.bat
   ```
2. **Start Backend Servers:**
   ```cmd
   START_SERVERS.bat
   ```
   *(This launches both the Node.js API on port `3000` and the Python spaCy server on port `5001`).*

---

### Method 2: Manual Setup

#### 1. Setup & Start spaCy NLP Backend
```cmd
cd backend\nlp
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python spacy_server.py
```

#### 2. Setup & Start Node.js API Gateway
```cmd
cd backend
npm install
# Copy environment template
copy .env.example .env
npm start
```

#### 3. Build & Load Chrome Extension
```cmd
cd extension
npm install
npm run build
```
1. Open Google Chrome and navigate to `chrome://extensions/`.
2. Toggle on **Developer mode** (top right corner).
3. Click **Load unpacked** and select the `WebSense-AI/extension/dist` (or `extension`) directory.

---

## 🎤 Sample Voice Commands

| Category | Natural Voice Command | Resolved Action |
| :--- | :--- | :--- |
| **Navigation** | *"Could you please scroll down a bit?"* | `scroll` (direction: down) |
| **Interaction** | *"Click on the first submit button"* | `click` (target: button, index: 1) |
| **Discovery** | *"Show me all available links on this page"* | `show` (target: link, highlight: true) |
| **Tabs** | *"Please open a new browser tab"* | `tab` (action: create) |
| **Forms** | *"Fill out this application form with my saved profile"* | `form_fill` (agent triggered) |

---

## 👥 The Team & Contributors

This project was engineered as a **Final Year Project (FYP)** by:

<div align="center">

| [<img src="https://github.com/Sameer45-Ali.png" width="100px;"/><br /><sub><b>Sameer Ali</b></sub>](https://github.com/Sameer45-Ali) | [<img src="https://github.com/yasir2340na.png" width="100px;"/><br /><sub><b>Yasir</b></sub>](https://github.com/yasir2340na) | [<img src="https://github.com/rehamdil.png" width="100px;"/><br /><sub><b>Rehamdil</b></sub>](https://github.com/rehamdil) |
| :---: | :---: | :---: |
| Full-Stack & AI Integration | NLP & Extension Core | Deep Learning & Agents |

</div>

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
