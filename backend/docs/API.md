# NoDiabeto API

Base path `/api`. JSON in, JSON out. Login uses an HttpOnly cookie named `session`, so the
frontend calls the API with plain relative `fetch()` from the same address.

Errors look like `{"detail": "message"}`. Body validation errors (422) use FastAPI's list form
`{"detail": [{"type": "missing", "msg": "...", ...}]}`, which `script.js` already handles.

| Method | Path | Login | Purpose |
|---|---|---|---|
| POST | `/auth/signup` | no | Create account and log in. 201, 409 if email exists |
| POST | `/auth/login` | no | Log in. 401 `Email or password is incorrect.` |
| GET | `/auth/me` | yes | `{"user": {id, name, email}}`, 401 if not logged in |
| POST | `/auth/logout` | no | Ends the session. 204, no body |
| POST | `/predictions` | yes | Run the model, save the result, return it. 201 |
| GET | `/predictions?limit=&offset=` | yes | History, newest first |
| GET | `/predictions/{id}` | yes | One saved result. 404 if not yours |
| GET | `/dashboard` | yes | Latest result, change, trend |
| GET | `/health` | no | `{"status": "ok", "model": "XGBoost"}` |

## Bodies

`POST /auth/signup`: `{"fullName": "Ana", "email": "ana@example.com", "password": "min 8 chars"}`

`POST /auth/login`: `{"email": "...", "password": "..."}`

`POST /predictions` (all ten required; extra fields such as the old `Stroke` are ignored):

| Field | Values |
|---|---|
| GenHlth | 1 to 5 (1 = excellent, 5 = poor) |
| HighBP, HighChol, DiffWalk, HeartDiseaseorAttack, PhysActivity | 0 or 1 |
| BMI | 12 to 98 (the frontend calculates it from height and weight) |
| Age | 1 to 13 (1 = 18-24, 2 = 25-29, ... 13 = 80+) |
| PhysHlth | 0 to 30 (days of poor physical health in the last 30) |
| Education | 1 to 6 (1 = no schooling ... 6 = college graduate) |

## Prediction result

Returned by `POST /predictions` and `GET /predictions/{id}`, and as `latest` in `/dashboard`.

```json
{
  "id": 12,
  "createdAt": "2026-12-12T07:30:00+00:00",
  "riskLevel": "High",
  "riskScore": 54.5,
  "confidence": 54.5,
  "baselineScore": 34.4,
  "realWorldRisk": 17.5,
  "meaning": "Your answers match a pattern ...",
  "riskLevels": [{"name": "Low", "minScore": 0}, {"name": "Moderate", "minScore": 39},
                 {"name": "High", "minScore": 51}, {"name": "Very high", "minScore": 64}],
  "recommendations": [{"title": "Get a blood sugar test.", "reason": "..."}],
  "factorsRaising":  [{"label": "High cholesterol", "valueText": "Yes", "impact": 9.6, "modifiable": false}],
  "factorsLowering": [{"label": "Age group", "valueText": "40 to 44", "impact": -8.1, "modifiable": false}],
  "allFactors": ["same shape, all 10 answers, largest effect first"],
  "answersReadable": [{"label": "Age group", "valueText": "40 to 44"}]
}
```

* `riskScore` (0 to 100) is the model's probability of diabetes, in percent, on the 50/50 training scale.
* `realWorldRisk` is the same probability converted to the real-world rate (13.93% of BRFSS 2015 respondents).
* `confidence` is the probability of the predicted class: `max(p, 1 - p)`.
* `impact` is in score points, compared with a typical respondent without diabetes.
  Positive raises the score, negative lowers it. All impacts add up to `riskScore - baselineScore`
  (`baselineScore` is the average score of the reference respondents without diabetes).
* `factorsRaising` / `factorsLowering` hold at most 3 items each.

## History and dashboard

`GET /predictions` returns
`{"items": [{id, createdAt, riskScore, confidence, riskLevel}], "total": 7}`.
`limit` is 1 to 100 (default 20).

`GET /dashboard` returns
`{"hasResult": true, "latest": {full result}, "changeSincePrevious": -3.2, "trend": [{riskScore, createdAt}], "total": 7}`.
`trend` holds the last 10 checks, oldest first. `changeSincePrevious` is `null` after the first check.
With no results yet: `{"hasResult": false, "latest": null, "changeSincePrevious": null, "trend": [], "total": 0}`.
