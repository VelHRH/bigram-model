from config import BEGINNING_CHAR, load_chars
from data import load_words
from bigram import bigram_probabilities, count_bigrams
from generator import generate_cities
# from visualize import save_heatmap, save_probability_heatmap


if __name__ == "__main__":
    
    words = load_words("cities_ascii.txt")
    char_to_index, index_to_char, alphabet = load_chars(words)
    bigram_counts = count_bigrams(words, char_to_index)
    probabilities_matrix = bigram_probabilities(bigram_counts, smoothing=1.0)
    generate_cities(probabilities_matrix, index_to_char, char_to_index)
    
    # save_heatmap(bigram_counts, index_to_char)
    # save_probability_heatmap(probabilities_matrix, alphabet)

