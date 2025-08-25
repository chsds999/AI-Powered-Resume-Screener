import re
from collections import Counter
from typing import List, Set

# Strip URLs, emails, and punctuation
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")
MULTISPACE_RE = re.compile(r"\s+")

# Token regex (letters only after cleaning)
WORD_RE = re.compile(r"[a-zA-Z]{2,}")

# Expanded stopwords, including common JD filler words
COMMON_STOP = set("""a about above after again against all am an and any are aren't as at be because been before
being below between both but by can't cannot could couldn't did didn't do does doesn't doing don't down during each few
for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his
how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself no nor not of off
on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's should shouldn't so some such
than that that's the their theirs them themselves then there there's these they they'd they'll they're they've this those
through to too under until up very was wasn't we we'd we'll we're we've were weren't what what's when when's where where's
which while who who's whom why why's with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves
job apply city save best more all around eligible campus provide please position office like world type out show how get can
resume university epic madison lake geneva people on site on-site fit surrounded customers customer
""".split())

# Lightweight tech lexicon to prioritize meaningful keywords
TECH_TERMS: Set[str] = set("""
python java javascript typescript go golang c c++ csharp c# kotlin rust sql nosql html css react reactjs nextjs redux tailwind
node nodejs express nestjs fastapi flask django spring grpc protobuf rest graphql websocket websocket kafka rabbitmq pubsub
redis memcached postgresql postgres mysql sqlite dynamodb mongodb spanner bigquery snowflake clickhouse elasticsearch solr
airflow flink spark hadoop hive presto trino kubernetes k8s docker container helm terraform pulumi nomad vault consul istio
aws gcp azure lambda ec2 s3 rds ecs eks gke iam kms vpc cloudwatch cloudtrail datadog newrelic sentry grafana prometheus otel
opentelemetry tracing logging metrics ci cd cicd jenkins github actions gitlab runner argo argoCD tilt tiltfile tilt-ci
feature flag launchdarkly split io canary blue green rollback chaos sre slo sla p50 p95 p99 latency throughput availability
idempotent backpressure rate limit retry circuit breaker cache caching write through write back bloom filter compaction
schema migration bluegreen zero downtime
""".split())

def normalize(text: str) -> str:
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)  # keep spaces, remove punctuation/numbers
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text

def tokenize(text: str) -> List[str]:
    # Assumes normalized text
    return WORD_RE.findall(text)

def extract_keywords(text: str, k: int = 40) -> List[str]:
    """
    Extract top keywords, prioritizing tech terms and de-emphasizing common filler words.
    """
    toks = [t for t in tokenize(text) if t not in COMMON_STOP]
    if not toks:
        return []
    freq = Counter(toks)
    # Boost tech terms
    boosted = Counter()
    for w, c in freq.items():
        weight = c * (3 if w in TECH_TERMS else 1)
        boosted[w] += weight
    # Return top-k unique tokens
    return [w for w, _ in boosted.most_common(k)]

def top_ngrams(text: str, n: int = 2, k: int = 20) -> List[str]:
    toks = [t for t in tokenize(text) if t not in COMMON_STOP]
    grams = [" ".join(toks[i:i+n]) for i in range(len(toks)-n+1)]
    counts = Counter(grams)
    return [g for g, _ in counts.most_common(k)]