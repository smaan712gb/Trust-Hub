"""Run upstream measure() and separately check every character of each name."""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from sensitive_values import EVERYTHING, measure
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.offline_names import OfflineNamesResolver
from trusthub.vault.tokens import TOKEN


def benchmark(split):
    path = Path(__file__).parent / 'corpus' / f'set_{split}.json'
    docs = json.loads(path.read_text(encoding='utf-8').replace('<join>', ''))
    base = [PatternResolver(EVERYTHING,strict=True)]
    resolvers = [*base, OfflineNamesResolver()]
    SemanticTokenizer(TokenVault(), resolvers).tokenize('Please call Avery Penwick.')
    result = dict(strict=measure(docs,base), candidate=measure(docs,resolvers))
    count, full, hidden, elapsed = Counter(), Counter(), Counter(), []
    for doc in docs:
        raw = doc['text']
        vault = TokenVault()
        start = time.perf_counter()
        coded = SemanticTokenizer(vault,resolvers).tokenize(raw)
        elapsed.append(time.perf_counter()-start)
        pos, mask, parts = 0, bytearray(), []
        for match in TOKEN.finditer(coded):
            plain = coded[pos:match.start()]
            value = vault.value_of(match.group())
            assert value is not None
            parts.extend([plain,value])
            mask.extend(bytes(len(plain)))
            mask.extend(b'\1'*len(value))
            pos = match.end()
        parts.append(coded[pos:])
        mask.extend(bytes(len(coded)-pos))
        assert ''.join(parts)==raw and len(mask)==len(raw)
        visible = TOKEN.sub(' ',coded)
        for item in doc['sensitive']:
            kind, value = item['kind'], item['value']
            if kind not in ('PERSON','ORG'):
                continue
            count[kind] += 1
            hidden[kind] += value not in visible
            matches = list(re.finditer(re.escape(value), raw))
            full[kind] += bool(matches) and all(
                mask[i] for m in matches for i in range(m.start(),m.end()) if raw[i].isalnum())
    for k in count:
        assert f'{hidden[k]}/{count[k]}'==result['candidate']['by_kind'][k]
    result.update(names=sum(count.values()), hidden=sum(hidden.values()), full=sum(full.values()),
                  fully_covered_by_kind=dict(full), mean_ms=round(1000*sum(elapsed)/len(docs),4))
    return result


if __name__=='__main__':
    print(json.dumps({s:benchmark(s) for s in sys.argv[1]},indent=2))
