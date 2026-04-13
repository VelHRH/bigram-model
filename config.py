BEGINNING_CHAR = "#"

def load_chars(names: list[str]):
  alphabet = [BEGINNING_CHAR] + sorted(list(set(''.join(names))))

  char_to_index = {ch: i for i, ch in enumerate(alphabet)}
  index_to_char = {i: ch for ch, i in char_to_index.items()}

  return char_to_index, index_to_char, alphabet
