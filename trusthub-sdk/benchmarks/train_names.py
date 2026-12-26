"""Train only on A-D. Offline dependencies numpy and scikit-learn."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from trusthub.vault import offline_names as names


def labelled(doc):
    text = doc['text']
    mask = bytearray(len(text))
    for item in doc['sensitive']:
        if item['kind'] not in {'PERSON', 'ORG'}:
            continue
        value = item['value']
        pos = text.find(value)
        while pos != -1 and value:
            mask[pos:pos+len(value)] = b'\1' * len(value)
            pos = text.find(value, pos + len(value))
    spans = list(names._WORD.finditer(text))
    y = [int(any(mask[m.start():m.end()])) for m in spans]
    ordinary = Counter(m.group().casefold() for m, tag in zip(spans,y)
                       if not tag and m.group().isalpha())
    return text, spans, y, ordinary


def train(sets):
    assert sets and set(sets) <= set('abcd')
    docs = []
    for split in sets:
        path = Path(__file__).parent / 'corpus' / f'set_{split}.json'
        docs.extend(labelled(doc) for doc in json.loads(
            path.read_text(encoding='utf-8').replace('<join>', '')))
    totals = sum((d[3] for d in docs), Counter())
    common = {word:min(count, 24) for word,count in sorted(totals.items()) if count>=2}
    features, labels_all = [], []
    for text, spans, labels, words in docs:
        # Estimate word frequency outside the current document.
        local = common.copy()
        for word in words:
            n = totals[word] - words[word]
            local[word] = min(n, 24) if n>=2 else 0
        features.extend(names._features(text, spans, local))
        labels_all.extend(labels)
    model = HistGradientBoostingClassifier(learning_rate=.115, max_leaf_nodes=13,
        max_iter=105, l2_regularization=1.5, min_samples_leaf=10,
        early_stopping=False, random_state=0)
    model.fit(features,labels_all)
    trees = []
    for (tree,) in model._predictors:
        table = []
        for n in tree.nodes:
            if n['is_leaf']:
                table.append([float(n['value'])])
            else:
                table.append([int(n['feature_idx']),float(n['num_threshold']),
                              int(n['left']),int(n['right'])])
        trees.append(table)
    result = dict(prior=float(model._baseline_prediction.item()), trees=trees,
                  common=common)
    check = [names._margin(row, result) for row in features]
    np.testing.assert_allclose(model.decision_function(features), check, rtol=1e-11, atol=1e-11)
    filename = Path(names.__file__).with_name('name_trees.json')
    filename.write_text(json.dumps(result, separators=(',',':'))+'\n',encoding='utf-8')
    print('training sets',sets,'tokens',len(labels_all),
          'ordinary words',len(common),'bytes',filename.stat().st_size)


if __name__ == '__main__':
    train(sys.argv[1] if len(sys.argv)>1 else 'abcd')
