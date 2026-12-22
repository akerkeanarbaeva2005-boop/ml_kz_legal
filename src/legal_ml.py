"""
Inference service for the Kazakhstan legal ML prototype.
Backend imports LegalMLService after the notebook has trained and saved artifacts.
"""
from pathlib import Path
import joblib
import numpy as np

class LegalMLService:
    def __init__(self, model_dir="models"):
        self.model_dir = Path(model_dir)
        self.classifier = joblib.load(self.model_dir / "legal_sphere_classifier.joblib")
        self.vectorizer = joblib.load(self.model_dir / "tfidf_vectorizer.joblib")
        self.matrix = joblib.load(self.model_dir / "tfidf_matrix.joblib")
        self.records = joblib.load(self.model_dir / "legal_records.joblib")

    def analyze_case(self, case_text: str, top_k: int = 5):
        if not isinstance(case_text, str) or len(case_text.strip()) < 20:
            raise ValueError("Описание дела должно содержать хотя бы 20 символов.")

        cleaned = case_text.lower()
        import re
        cleaned = re.sub(r"https?://\\S+", " ", cleaned)
        cleaned = re.sub(r"[^а-яёa-z0-9№\\s]", " ", cleaned)
        cleaned = re.sub(r"\\s+", " ", cleaned).strip()

        query_vec = self.vectorizer.transform([cleaned])
        probabilities = self.classifier.predict_proba([cleaned])[0]
        best_idx = int(np.argmax(probabilities))
        predicted_sphere = str(self.classifier.classes_[best_idx])
        confidence = float(probabilities[best_idx])

        similarities = (self.matrix @ query_vec.T).toarray().ravel()
        top_indices = np.argsort(similarities)[::-1][:top_k]

        articles = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score <= 0:
                continue
            row = self.records[int(idx)]
            articles.append({
                "title": row.get("article_title") or row.get("title") or "Без названия",
                "document": row.get("title", ""),
                "article_no": row.get("article_no", ""),
                "legal_sphere": row.get("legal_sphere_ru", ""),
                "status": row.get("status", ""),
                "url": row.get("url", ""),
                "relevance": round(score, 4),
                "text": (row.get("article_text") or "")[:2500]
            })

        return {
            "predicted_legal_sphere": predicted_sphere,
            "confidence": round(confidence, 4),
            "articles": articles,
            "warning": (
                "Информационный ML-прототип, не юридическое заключение и не прогноз решения суда. "
                "Проверьте действующую редакцию нормы на официальном ресурсе Adilet."
            )
        }
