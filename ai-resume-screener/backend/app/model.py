from typing import List, Dict, Any, Set
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from .utils import normalize, extract_keywords, top_ngrams, tokenize, COMMON_STOP, TECH_TERMS

@dataclass
class ScreenResult:
    match_score: float
    missing_keywords: List[str]
    top_overlaps: List[str]
    suggested_bullets: List[str]
    debug: Dict[str, Any]

class ScreenerModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1,2),
            min_df=1,
            max_df=0.95
        )

    def _token_set(self, text: str) -> Set[str]:
        return set([t for t in tokenize(text) if t not in COMMON_STOP])

    def screen(self, resume_text: str, job_text: str) -> ScreenResult:
        r = normalize(resume_text)
        j = normalize(job_text)

        # TF-IDF cosine similarity
        X = self.vectorizer.fit_transform([r, j])
        cos = float(cosine_similarity(X[0], X[1]).flatten()[0])

        # Token Jaccard overlap as a fallback/augmenter
        r_set = self._token_set(r)
        j_set = self._token_set(j)
        inter = len(r_set & j_set)
        union = max(1, len(r_set | j_set))
        jacc = inter / union

        # Hybrid score: 80% cosine + 20% Jaccard to avoid zeroes on sparse text
        sim = 0.8 * cos + 0.2 * jacc
        match_score = float(np.clip(sim * 100.0, 0, 100))

        # Keywords (prioritize tech; drop filler)
        resume_terms = set(extract_keywords(r, k=50))
        job_terms_list = extract_keywords(j, k=50)

        # Missing: tech terms from JD not in resume; if too few, include top non-tech but filtered
        missing = [t for t in job_terms_list if t not in resume_terms and (t in TECH_TERMS)]
        if len(missing) < 8:
            # Add additional non-stopwords, alphabetic tokens, length>=3
            fallback_terms = [t for t in job_terms_list if t not in resume_terms]
            # Filter obvious junk
            fallback_terms = [t for t in fallback_terms if t.isalpha() and len(t) >= 3 and t not in {"city","apply","university","job","best","save","office","people","world"}]
            for t in fallback_terms:
                if t not in missing:
                    missing.append(t)
                if len(missing) >= 15:
                    break

        # Overlaps (bigrams)
        top_overlaps = top_ngrams(r, n=2, k=50)
        j_ngrams = set(top_ngrams(j, n=2, k=50))
        top_overlaps = [g for g in top_overlaps if g in j_ngrams][:10]

        # Suggested bullets tailored to missing keywords
        suggested_bullets = []
        for kw in missing[:6]:
            if kw in {"kubernetes","eks","gke"}:
                suggested_bullets.append("Implemented Kubernetes autoscaling and canary deploys, improving uptime and reducing MTTR by 30%.")
            elif kw in {"grpc","protobuf"}:
                suggested_bullets.append("Adopted gRPC with protobuf, cutting P99 latency by 25% and hardening service contracts.")
            elif kw in {"redis","cache","caching"}:
                suggested_bullets.append("Added Redis caching and request coalescing to reduce DB load by 40% and improve P95 latency.")
            elif kw in {"kafka","pubsub","streaming"}:
                suggested_bullets.append("Built Kafka pipelines with idempotent consumers, ensuring reliable event processing at scale.")
            elif kw in {"terraform","iac","infrastructure"}:
                suggested_bullets.append("Provisioned cloud resources with Terraform and modules, enabling repeatable, auditable IaC.")
            elif kw in {"otel","prometheus","observability","tracing","metrics","logging"}:
                suggested_bullets.append("Rolled out OpenTelemetry tracing and Prometheus metrics, accelerating incident triage by 35%.")
            else:
                suggested_bullets.append(f"Delivered {kw}-focused improvements with measurable impact on latency, reliability, or cost.")

        debug = {
            "similarity_cosine": cos,
            "similarity_jaccard": jacc,
            "resume_terms": sorted(list(resume_terms))[:50],
            "job_terms": job_terms_list[:50]
        }

        return ScreenResult(
            match_score=match_score,
            missing_keywords=missing[:15],
            top_overlaps=top_overlaps,
            suggested_bullets=suggested_bullets,
            debug=debug
        )