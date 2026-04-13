import torch
from config import BEGINNING_CHAR

def generate_cities(probabilities_matrix, index_to_char, char_to_index, num_samples=5):
    beginning_ix = char_to_index[BEGINNING_CHAR]
    end_ix = char_to_index[BEGINNING_CHAR]
    for _ in range(num_samples):
        city = []
        ix = beginning_ix
        while True:
            p = probabilities_matrix[ix]
            ix = torch.multinomial(p, num_samples=1, replacement=True).item()
            if ix == end_ix:
                break
            city.append(index_to_char[ix])

        print("".join(city))