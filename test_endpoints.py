import httpx
import json

base_url = 'http://127.0.0.1:8000'
out = []

def log(msg):
    out.append(msg)
    print(msg)

log('--- Health Check ---')
r = httpx.get(f'{base_url}/health')
log(json.dumps(r.json(), indent=2))

log('\n--- POST /query (Miss) ---')
q1 = {'query': 'What is machine learning and how does it relate to artificial intelligence?'}
r1 = httpx.post(f'{base_url}/query', json=q1, timeout=60.0)
log(f'Status: {r1.status_code}')
d1 = r1.json()
log(f"Cache Hit: {d1.get('cache_hit')}")
log(f"Dominant Cluster: {d1.get('dominant_cluster')}")
log(f"Results length: {len(d1.get('results', []))}")

log('\n--- GET /cache/stats ---')
r2 = httpx.get(f'{base_url}/cache/stats')
log(json.dumps(r2.json(), indent=2))

log('\n--- POST /query (Hit) ---')
q2 = {'query': 'Can you explain machine learning and its relationship to AI?'}
r3 = httpx.post(f'{base_url}/query', json=q2, timeout=60.0)
log(f'Status: {r3.status_code}')
d3 = r3.json()
log(f"Cache Hit: {d3.get('cache_hit')}")
log(f"Similarity: {d3.get('similarity_score')}")

log('\n--- DELETE /cache ---')
r4 = httpx.delete(f'{base_url}/cache')
log(json.dumps(r4.json(), indent=2))

log('\n--- GET /cache/stats ---')
r5 = httpx.get(f'{base_url}/cache/stats')
log(json.dumps(r5.json(), indent=2))

with open('api_test_results.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(out))
