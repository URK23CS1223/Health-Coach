# Personal Health Coach – Project Documentation

## 1. Overview
Personal Health Coach is a lightweight AI-assisted system that compresses health history data and provides personalized wellness recommendations using semantic understanding. The project focuses on low processing cost, responsible AI usage, and simplicity.

---

## 2. Problem Statement
Health and wellness data is often unstructured and difficult to analyze efficiently. This project addresses the challenge of extracting meaningful wellness insights from free-text health notes without relying on heavy or expensive AI models.

---

## 3. System Design
The system uses text compression to reduce storage requirements and semantic embeddings to understand the meaning of health notes. Wellness recommendations are matched using cosine similarity.

---

## 4. AI Usage
AI is used only for semantic understanding of user health notes. The system does not diagnose medical conditions or provide clinical treatment.

---

## 5. Compression Strategy
Health notes are compressed using gzip before processing, reducing memory and storage usage.

---

## 6. Workflow
1. User provides health notes
2. Notes are compressed
3. AI generates embeddings
4. Semantic matching selects relevant wellness recommendations
5. Suggestions are displayed to the user

---

## 7. Limitations
- Requires internet access for AI inference
- Not intended for medical diagnosis
- Designed as a demonstration project

---

## 8. Conclusion
This project demonstrates how AI can be used responsibly and efficiently for wellness guidance while maintaining low computational overhead.
