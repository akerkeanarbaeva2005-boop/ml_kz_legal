# Backend contract

## Python call
```python
from src.legal_ml import LegalMLService
service = LegalMLService("models")
payload = service.analyze_case(case_text, top_k=5)
```

## Suggested API
`POST /api/analyze`

Request:
```json
{"case_text": "Описание ситуации без персональных данных"}
```

Response: return the dictionary from `analyze_case()` as JSON.

## Important
The model predicts a broad legal sphere from law-text labels and retrieves similar legal articles.
It does not predict a court verdict or replace a lawyer.
