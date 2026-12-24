"""Write a tiny taxonomy (same samples for train/val/test) for an overfitting check.

python -m tools.make_subset datasets/ShapeNet_aeroplane_category.json datasets/overfit.json 8
"""
import json
import sys


def main(source, target, count):
    with open(source, encoding='utf-8') as file:
        first = json.load(file)[0]
    samples = first['train'][:int(count)]
    first.update(train=samples, val=samples, test=samples)
    with open(target, 'w', encoding='utf-8') as file:
        json.dump([first], file)


if __name__ == '__main__':
    main(*sys.argv[1:4])
