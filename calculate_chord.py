from process_overtones import calculate_dissonance, load_aiff
import itertools
from tqdm import tqdm
import json

DISSONANCE_DICT_PATH = './dissonance.json'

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


def load_dissonance_dict():
    main()
    with open(DISSONANCE_DICT_PATH, 'r') as f:
        return json.load(f)


def main():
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