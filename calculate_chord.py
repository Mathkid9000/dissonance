from process_overtones import calculate_dissonance, load_aiff
import itertools
from tqdm import tqdm
import json
import numpy as np

DISSONANCE_DICT_PATH = './dissonance.json'
RANDOM_DISSONANCE_DICT_PATH = './rand_dissonance.json'

def chord_permutations(L=4, n=12):
    permutations = []
    for dim in itertools.product(*([ range(1) ] + [ range(n+1) for _ in range(L-1) ])):
        if len(set(dim)) != L:
            continue

        is_ascending = True
        for i in range(L - 1):
            if dim[i] > dim[i+1]:
                is_ascending = False
                break

        if is_ascending:
            permutations.append(dim)
    return permutations


def random_chords(n=100000):
    dissonance_dict = dict()
    base_freqs, base_amps = load_aiff()

    perms = []
    for _ in range(n):
        perms.append(sorted([ 0, np.random.random() * 12, np.random.random() * 12, np.random.random() * 12 ]))
        
    for perm in tqdm(perms, desc='Calculating dissonance', total=len(perms)):
        pairs = [ [ base_freqs * pow(2, n/12), base_amps ] for n in perm ]
        flat_pairs = list(itertools.chain.from_iterable(pairs))
        dissonance_dict[','.join([ str(i) for i in perm ])] = calculate_dissonance(*flat_pairs)

    with open(RANDOM_DISSONANCE_DICT_PATH, 'w') as f:
        json.dump(dissonance_dict, f)


def load_dissonance_dict():
    # main()
    with open(DISSONANCE_DICT_PATH, 'r') as f:
        return json.load(f)

    
def load_rand_dissonance_dict():
    # main()
    with open(RANDOM_DISSONANCE_DICT_PATH, 'r') as f:
        return json.load(f)


def main():
    random_chords()
    perms = chord_permutations()
    dissonance_dict = dict()
    base_freqs, base_amps = load_aiff()

    for perm in tqdm(perms, desc='Calculating dissonance', total=len(perms)):
        pairs = [ [ base_freqs * pow(2, n/12), base_amps ] for n in perm ]
        flat_pairs = list(itertools.chain.from_iterable(pairs))
        dissonance_dict[','.join([ str(i) for i in perm ])] = calculate_dissonance(*flat_pairs)

    with open(DISSONANCE_DICT_PATH, 'w') as f:
        json.dump(dissonance_dict, f)

    items = sorted(dissonance_dict, key=dissonance_dict.get, reverse=True)[:10]
    for k in items:
        print(f'{k}: {dissonance_dict[k]:.03f}')
    print('...')
    items = sorted(dissonance_dict, key=dissonance_dict.get, reverse=False)[:10]
    for k in items:
        print(f'{k}: {dissonance_dict[k]:.03f}')

if __name__ == "__main__":
    main()